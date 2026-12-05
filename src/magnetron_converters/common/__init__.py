# +---------------------------------------------------------------------+
# | (c) 2026 Mario Sieg <mario.sieg.64@gmail.com>                       |
# | Licensed under the Apache License, Version 2.0                      |
# |                                                                     |
# | Website : https://mariosieg.com                                     |
# | GitHub  : https://github.com/MarioSieg                              |
# | License : https://www.apache.org/licenses/LICENSE-2.0               |
# +---------------------------------------------------------------------+

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any

from magnetron import Tensor, DType
from magnetron.snapshot import SnapshotWriter

from magnetron._magnetron_bindings import SnapshotStreamReader
from huggingface_hub import snapshot_download
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TaskProgressColumn, TextColumn, TimeRemainingColumn, TransferSpeedColumn
from rich.table import Table
from safetensors import safe_open

import torch

console = Console()

_SKIPPED_HF_SUFFIXES: frozenset[str] = frozenset({'rotary_emb.inv_freq'})
_DROPPED_MAG_PREFIXES: tuple[str, ...] = ('visual.', 'vision_tower.', 'mtp.')

MagKeyFor = Callable[[str], str | None]


_TORCH_FOR_MAG: dict[DType, torch.dtype] = {DType.f16: torch.float16, DType.bf16: torch.bfloat16, DType.f32: torch.float32}
_MAG_DTYPE_NAMES: dict[str, DType] = {dt.name: dt for dt in _TORCH_FOR_MAG}
_MAG_FOR_STR: dict[str, DType] = {'float16': DType.f16, 'bfloat16': DType.bf16, 'float32': DType.f32}


def mag_dtype_from_str(dtype_str: str) -> DType:
    return _MAG_DTYPE_NAMES[dtype_str]


def mag_to_torch_dtype(mag_dtype: DType) -> torch.dtype:
    return _TORCH_FOR_MAG[mag_dtype]


def mag_dtype_from_str(dtype_str: str) -> DType:
    return _MAG_FOR_STR[dtype_str]


def fmt_bytes(n: float) -> str:
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if abs(n) < 1024.0 or unit == 'TiB':
            return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.2f} {unit}'
        n /= 1024.0
    raise AssertionError


def json_safe(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: json_safe(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, frozenset)):
        return sorted(json_safe(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    return value


def download_repo(repo: str, allow_patterns: list[str] | None = None) -> str:
    console.print(f'Downloading model {repo} from Hugging Face...', style='dim')
    return snapshot_download(repo_id=repo, ignore_patterns=['*.pt', '*.bin'], allow_patterns=allow_patterns)


def load_hf_config(repo_dir: str, filename: str = 'config.json') -> dict[str, Any]:
    path = os.path.join(repo_dir, filename)
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def text_model_type(hf_cfg: dict[str, Any], default: str) -> str:
    text = hf_cfg.get('text_config')
    if text is not None:
        return text.get('model_type', default)
    return hf_cfg.get('model_type', default)


def load_tokenizer_json(repo_dir: str) -> str | None:
    path = os.path.join(repo_dir, 'tokenizer.json')
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return f.read()


def iter_safetensor_shards(repo_dir: str, stem: str = 'model') -> list[str]:
    index_path = os.path.join(repo_dir, f'{stem}.safetensors.index.json')
    if os.path.exists(index_path):
        with open(index_path, encoding='utf-8') as f:
            index = json.load(f)
        shards = sorted(set(index['weight_map'].values()))
        return [os.path.join(repo_dir, s) for s in shards]
    shards = sorted(glob.glob(os.path.join(repo_dir, f'{stem}-*.safetensors')))
    if shards:
        return shards
    single = os.path.join(repo_dir, f'{stem}.safetensors')
    if os.path.exists(single):
        return [single]
    raise FileNotFoundError(f'No {stem}*.safetensors weights found in {repo_dir}.')


@dataclass(frozen=True, slots=True)
class TensorPlan:
    shard: str
    hf_key: str
    mag_key: str
    shape: tuple[int, ...]
    dtype: DType

    @property
    def numbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.size


def plan_tensors(repo_dir: str, *, mag_key_for: MagKeyFor, dtype_for: Callable[[str], DType], shard_stem: str = 'model') -> list[TensorPlan]:
    plan: list[TensorPlan] = []
    seen: dict[str, str] = {}
    for shard in iter_safetensor_shards(repo_dir, shard_stem):
        with safe_open(shard, framework='pt') as f:
            for hf_key in sorted(f.keys()):
                if any(hf_key.endswith(skip) for skip in _SKIPPED_HF_SUFFIXES):
                    continue
                mag_key = mag_key_for(hf_key)
                if mag_key is None or mag_key.startswith(_DROPPED_MAG_PREFIXES):
                    continue
                if mag_key in seen:
                    raise KeyError(f'{mag_key} appears in both {os.path.basename(seen[mag_key])} and {os.path.basename(shard)}')
                seen[mag_key] = shard
                plan.append(
                    TensorPlan(shard=shard, hf_key=hf_key, mag_key=mag_key, shape=tuple(f.get_slice(hf_key).get_shape()), dtype=dtype_for(mag_key))
                )
    if not plan:
        raise RuntimeError('No convertible tensors found in the safetensors shards.')
    return plan


def dtype_policy(mag_dtype: DType, fp32_suffixes: Iterable[str] = ()) -> Callable[[str], DType]:
    keep = tuple(fp32_suffixes)
    return lambda mag_key: DType.f32 if mag_key.endswith(keep) else mag_dtype


def check_shapes(plan: list[TensorPlan], expected: dict[str, tuple[int, ...]]) -> None:
    found = {entry.mag_key: entry.shape for entry in plan}
    for key, shape in expected.items():
        got = found.get(key)
        if got is None:
            raise KeyError(f'Checkpoint has no tensor for {key}')
        if got != shape:
            raise ValueError(f'{key} is {got} in the checkpoint but the config implies {shape}')


def check_layers(plan: list[TensorPlan], num_hidden_layers: int, attn_module_for: Callable[[int], str], prefix: str = 'layers') -> None:
    modules: dict[int, set[str]] = {}
    for entry in plan:
        parts = entry.mag_key.split('.')
        if len(parts) > 2 and parts[0] == prefix and parts[1].isdigit():
            modules.setdefault(int(parts[1]), set()).add(parts[2])
    indices = set(modules)
    if indices != set(range(num_hidden_layers)):
        raise ValueError(f'Checkpoint has layers {sorted(indices)[:4]}...{sorted(indices)[-4:]}, config says {num_hidden_layers} layers')
    for i in sorted(indices):
        want = attn_module_for(i)
        if want not in modules[i]:
            raise ValueError(f'Layer {i} should be a {want} layer but the checkpoint has {sorted(modules[i])}')


def _load_one(entry: TensorPlan) -> Tensor:
    with safe_open(entry.shard, framework='pt') as f:
        src = f.get_tensor(entry.hf_key)
        src = src.to(mag_to_torch_dtype(entry.dtype)).contiguous()
        out = Tensor(src, dtype=entry.dtype)
    del src
    return out


@dataclass(frozen=True, slots=True)
class SnapshotStats:
    repo: str
    snap_file: str
    mag_dtype: DType
    tensor_count: int
    payload_numbytes: int
    blob_numbytes: int
    source_numbytes: int
    tokenizer_numbytes: int
    metadata_numbytes: int | None = None
    file_numbytes: int | None = None
    elapsed: float | None = None

    @property
    def planned(self) -> bool:
        return self.file_numbytes is None

    @property
    def padding_numbytes(self) -> int:
        return self.blob_numbytes - self.payload_numbytes

    @property
    def container_numbytes(self) -> int | None:
        if self.file_numbytes is None or self.metadata_numbytes is None:
            return None
        return self.file_numbytes - self.blob_numbytes - self.metadata_numbytes

    def rows(self) -> list[tuple[str, str]]:
        padding = self.padding_numbytes
        rows: list[tuple[str, str]] = [
            ('Source', self.repo),
            ('DType', self.mag_dtype.name),
            ('Tensors', f'{self.tensor_count}'),
            ('Payload', fmt_bytes(self.payload_numbytes)),
            ('Alignment padding', f'{fmt_bytes(padding)} ({padding / self.blob_numbytes:.3%})'),
            ('Data section', fmt_bytes(self.blob_numbytes)),
        ]
        tokenizer_note = f' (incl. {fmt_bytes(self.tokenizer_numbytes)} tokenizer)' if self.tokenizer_numbytes else ' (no tokenizer)'
        if self.metadata_numbytes is not None:
            rows.append(('Metadata', f'{fmt_bytes(self.metadata_numbytes)}{tokenizer_note}'))
        elif self.tokenizer_numbytes:
            rows.append(('Tokenizer in metadata', fmt_bytes(self.tokenizer_numbytes)))
        container = self.container_numbytes
        if container is not None:
            rows.append(('Container overhead', fmt_bytes(container)))
        if self.file_numbytes is not None:
            rows.append(('File size', fmt_bytes(self.file_numbytes)))
            rows.append(('Source shards', f'{fmt_bytes(self.source_numbytes)} ({self.file_numbytes / self.source_numbytes:.2f}x)'))
        else:
            rows.append(('Source shards', fmt_bytes(self.source_numbytes)))
        if self.elapsed is not None:
            rows.append(('Elapsed', f'{self.elapsed:.1f} s'))
            rows.append(('Throughput', f'{fmt_bytes(self.blob_numbytes / self.elapsed)}/s'))
        return rows


def _measure_snapshot(snap_file: str) -> tuple[int, int] | None:
    if not os.path.exists(snap_file):
        return None
    with SnapshotStreamReader(snap_file) as reader:
        return reader.blob_numbytes, len(reader.metadata.encode('utf-8'))


def _plan_stats(
    snap_file: str,
    *,
    repo: str,
    mag_dtype: DType,
    plan: list[TensorPlan],
    metadata: dict[str, Any],
    source_numbytes: int,
    tokenizer_numbytes: int,
    extra_tensors: dict[str, Tensor],
) -> SnapshotStats:
    probe = SnapshotWriter(snap_file, metadata)
    for entry in plan:
        probe.declare(entry.mag_key, entry.shape, entry.dtype)
    for key, tensor in extra_tensors.items():
        probe.declare(key, tensor.shape, tensor.dtype)
    written = _measure_snapshot(snap_file)
    if written is not None and written[0] != probe.blob_numbytes:
        console.print(
            f'{snap_file} holds a {fmt_bytes(written[0])} data section but this plan lays out '
            f'{fmt_bytes(probe.blob_numbytes)}, so the card reports the plan',
            style='yellow',
        )
        written = None
    return SnapshotStats(
        repo=repo,
        snap_file=snap_file,
        mag_dtype=mag_dtype,
        tensor_count=probe.tensor_count,
        payload_numbytes=probe.payload_numbytes,
        blob_numbytes=probe.blob_numbytes,
        source_numbytes=source_numbytes,
        tokenizer_numbytes=tokenizer_numbytes,
        metadata_numbytes=written[1] if written is not None else None,
        file_numbytes=os.path.getsize(snap_file) if written is not None else None,
    )


def _write_model_card(
    path: str, *, stats: SnapshotStats, config_title: str, cfg: object, plan: list[TensorPlan], extra_tensors: dict[str, Tensor], has_tokenizer: bool
) -> None:
    repo = stats.repo
    model_name = repo.split('/')[-1]
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'# {model_name} Magnetron Snapshot\n\n')
        f.write(f'This repository contains a Magnetron snapshot converted from the original Hugging Face model `{repo}`.\n\n')
        f.write('The snapshot is intended for inference with the Magnetron runtime. ')
        f.write(f'All convertible tensors are stored using `{stats.mag_dtype.short_name}` where applicable.\n\n')
        f.write('## Model details\n\n')
        f.write(f'- **Source model:** `{repo}`\n')
        f.write(f'- **Snapshot file:** `{stats.snap_file}`\n')
        f.write(f'- **Magnetron dtype mode:** `{stats.mag_dtype.short_name}`\n')
        f.write(f'- **Tokenizer:** {"embedded in the snapshot metadata" if has_tokenizer else "not included, bring your own"}\n\n')
        f.write('## Snapshot\n\n')
        if stats.planned:
            f.write('> Sizes are planned from the conversion plan, no snapshot was written next to this card.\n\n')
        f.write('| Metric | Value |\n')
        f.write('|---|---:|\n')
        for label, value in stats.rows():
            f.write(f'| {label} | `{value}` |\n')
        f.write('\n')
        f.write(f'## {config_title}\n\n')
        f.write('| Field | Value |\n')
        f.write('|---|---:|\n')
        for k, v in json_safe(cfg).items():
            if isinstance(v, (dict, list)):
                continue
            f.write(f'| `{k}` | `{v}` |\n')
        f.write('\n')
        f.write('## Tensor manifest\n\n')
        f.write('| Name | Shape | DType |\n')
        f.write('|---|---:|---|\n')
        rows = [(e.mag_key, e.shape, e.dtype) for e in plan] + [(k, t.shape, t.dtype) for k, t in extra_tensors.items()]
        for key, shape, dt in sorted(rows, key=lambda r: r[0]):
            shape_s = 'x'.join(str(x) for x in shape)
            f.write(f'| `{key}` | `{shape_s}` | `{dt.short_name}` |\n')


def _print_stats(stats: SnapshotStats) -> None:
    table = Table(title=stats.snap_file, title_style='bold', show_header=False, box=None, pad_edge=False)
    table.add_column(style='dim')
    table.add_column(justify='right')
    for label, value in stats.rows():
        table.add_row(label, value)
    console.print()
    console.print(table)


def convert_repo(
    repo: str,
    repo_dir: str,
    plan: list[TensorPlan],
    *,
    mag_dtype: DType,
    arch: str,
    model: str,
    cfg: object,
    config_title: str,
    out: str | None = None,
    write_model_card: bool = True,
    model_card_path: str = 'model_card.md',
    card_only: bool = False,
    tokenizer_dir: str | None = None,
    include_tokenizer: bool = True,
    extra_metadata: dict[str, Any] | None = None,
    extra_tensors: dict[str, Tensor] | None = None,
) -> str:
    extra_tensors = extra_tensors or {}
    hf_cfg = load_hf_config(repo_dir)
    tokenizer_json = load_tokenizer_json(tokenizer_dir or repo_dir) if include_tokenizer else None
    if include_tokenizer and tokenizer_json is None:
        console.print(f'{repo} ships no tokenizer.json, the snapshot will need one from elsewhere', style='yellow')

    total_bytes = sum(entry.numbytes for entry in plan) + sum(t.numel * t.dtype.size for t in extra_tensors.values())
    source_numbytes = sum(os.path.getsize(shard) for shard in dict.fromkeys(entry.shard for entry in plan))
    tokenizer_numbytes = len(tokenizer_json.encode('utf-8')) if tokenizer_json else 0
    snap_file: str = out or f'{repo.split("/")[-1].lower()}-{mag_dtype.short_name}.mag'

    metadata: dict[str, Any] = {
        'src_repo': repo,
        'src_fmt': 'safetensors',
        'arch': arch,
        'model': model,
        'dtype': mag_dtype.name,
        'mod_cfg': json_safe(cfg),
        'hf_cfg': hf_cfg,
    }
    if extra_metadata:
        metadata.update(json_safe(extra_metadata))  # type: ignore[arg-type]
    if tokenizer_json is not None:
        metadata['tokenizer_json'] = tokenizer_json

    if card_only:
        console.print(
            f'Planning {len(plan)} tensors ({fmt_bytes(total_bytes)} of {mag_dtype.short_name}) for {snap_file}, no weights written', style='dim'
        )
        stats = _plan_stats(
            snap_file,
            repo=repo,
            mag_dtype=mag_dtype,
            plan=plan,
            metadata=metadata,
            source_numbytes=source_numbytes,
            tokenizer_numbytes=tokenizer_numbytes,
            extra_tensors=extra_tensors,
        )
    else:
        console.print(f'Writing {len(plan)} tensors ({fmt_bytes(total_bytes)} of {mag_dtype.short_name}) to {snap_file}', style='dim')
        start = time.perf_counter()
        with SnapshotWriter(snap_file, metadata) as snap:
            for entry in plan:
                snap.declare(entry.mag_key, entry.shape, entry.dtype)
            for key, tensor in extra_tensors.items():
                snap.declare(key, tensor.shape, tensor.dtype)
            with Progress(
                TextColumn('{task.fields[name]}', style='cyan'),
                BarColumn(),
                TaskProgressColumn(),
                DownloadColumn(binary_units=True),
                TransferSpeedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                task = progress.add_task('convert', total=total_bytes, name='')
                for entry in plan:
                    progress.update(task, name=f'{entry.mag_key[-38:]:<38}')
                    snap.write(entry.mag_key, lambda entry=entry: _load_one(entry))
                    progress.advance(task, entry.numbytes)
                for key, tensor in extra_tensors.items():
                    progress.update(task, name=f'{key[-38:]:<38}')
                    snap.write(key, tensor.contiguous())
                    progress.advance(task, tensor.numel * tensor.dtype.size)
        stats = SnapshotStats(
            repo=repo,
            snap_file=snap_file,
            mag_dtype=mag_dtype,
            tensor_count=snap.tensor_count,
            payload_numbytes=snap.payload_numbytes,
            blob_numbytes=snap.blob_numbytes,
            source_numbytes=source_numbytes,
            tokenizer_numbytes=tokenizer_numbytes,
            metadata_numbytes=snap.metadata_numbytes,
            file_numbytes=os.path.getsize(snap_file),
            elapsed=time.perf_counter() - start,
        )

    if write_model_card or card_only:
        _write_model_card(
            model_card_path,
            stats=stats,
            config_title=config_title,
            cfg=cfg,
            plan=plan,
            extra_tensors=extra_tensors,
            has_tokenizer=tokenizer_json is not None,
        )
        console.print(f'Model card saved to {model_card_path}', style='dim')
    _print_stats(stats)
    return snap_file


@dataclass(frozen=True, slots=True)
class PipelineComponent:
    comp: str
    arch: str
    repo_dir: str
    mag_dtype: DType
    cfg: object
    config_title: str
    plan: list[TensorPlan]
    tokenizer_dir: str | None = None
    extra_metadata: dict[str, Any] | None = None

    def key(self, mag_key: str) -> str:
        return f'{self.comp}.{mag_key}'


def _component_metadata(repo: str, comp: PipelineComponent) -> tuple[dict[str, Any], int]:
    tokenizer_json = load_tokenizer_json(comp.tokenizer_dir) if comp.tokenizer_dir else None
    if comp.tokenizer_dir and tokenizer_json is None:
        console.print(f'{comp.tokenizer_dir} ships no tokenizer.json, the snapshot will need one from elsewhere', style='yellow')
    metadata: dict[str, Any] = {
        'src_repo': repo,
        'src_fmt': 'safetensors',
        'arch': comp.arch,
        'model': None,  # Filled by convert_pipeline
        'dtype': comp.mag_dtype.name,
        'mod_cfg': json_safe(comp.cfg),
        'hf_cfg': load_hf_config(comp.repo_dir),
        'comp': comp.comp,
    }
    if comp.extra_metadata:
        metadata.update(json_safe(comp.extra_metadata))  # type: ignore[arg-type]
    if tokenizer_json is not None:
        metadata['tokenizer_json'] = tokenizer_json
    return metadata, len(tokenizer_json.encode('utf-8')) if tokenizer_json else 0


def _write_pipeline_model_card(path: str, *, stats: SnapshotStats, comps: list[PipelineComponent], has_tokenizer: bool) -> None:
    repo = stats.repo
    model_name = repo.split('/')[-1]
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'# {model_name} Magnetron Snapshot\n\n')
        f.write(f'This repository contains a Magnetron pipeline snapshot converted from the original Hugging Face model `{repo}`.\n\n')
        f.write('The snapshot is intended for inference with the Magnetron runtime. It holds every network of the pipeline ')
        f.write(f'({", ".join(c.comp for c in comps)}) in one file; tensors are named `<network>.<name>`. ')
        f.write(f'All convertible tensors are stored using `{stats.mag_dtype.short_name}` where applicable.\n\n')
        f.write('## Model details\n\n')
        f.write(f'- **Source model:** `{repo}`\n')
        f.write(f'- **Snapshot file:** `{stats.snap_file}`\n')
        f.write(f'- **Magnetron dtype mode:** `{stats.mag_dtype.short_name}`\n')
        f.write(f'- **Networks:** {", ".join(f"`{c.comp}` ({c.mag_dtype.short_name})" for c in comps)}\n')
        f.write(f'- **Tokenizer:** {"embedded in the snapshot metadata" if has_tokenizer else "not included, bring your own"}\n\n')
        f.write('## Snapshot\n\n')
        if stats.planned:
            f.write('> Sizes are planned from the conversion plan, no snapshot was written next to this card.\n\n')
        f.write('| Metric | Value |\n')
        f.write('|---|---:|\n')
        for label, value in stats.rows():
            f.write(f'| {label} | `{value}` |\n')
        f.write('\n')
        for comp in comps:
            f.write(f'## {comp.config_title}\n\n')
            f.write('| Field | Value |\n')
            f.write('|---|---:|\n')
            for k, v in json_safe(comp.cfg).items():
                if isinstance(v, (dict, list)):
                    continue
                f.write(f'| `{k}` | `{v}` |\n')
            f.write('\n')
        f.write('## Tensor manifest\n\n')
        f.write('| Name | Shape | DType |\n')
        f.write('|---|---:|---|\n')
        for comp in comps:
            for entry in sorted(comp.plan, key=lambda e: e.mag_key):
                shape_s = 'x'.join(str(x) for x in entry.shape)
                f.write(f'| `{comp.key(entry.mag_key)}` | `{shape_s}` | `{entry.dtype.short_name}` |\n')


PIPELINE_COMPONENTS_KEY: str = 'comps'


def is_pipeline_snapshot(metadata: dict[str, Any]) -> bool:
    return isinstance(metadata.get(PIPELINE_COMPONENTS_KEY), dict)


def require_pipeline_snapshot(snapshot_file: str, metadata: dict[str, Any]) -> None:
    if is_pipeline_snapshot(metadata):
        return
    held: str = metadata.get('comp') or metadata.get('arch') or 'nameless'
    raise RuntimeError(
        f'{snapshot_file} holds a single {held} network. The pipeline runs from one snapshot with all its networks: '
        f'convert the checkpoint again, or merge the per-network files with merge-snapshots'
    )


def pipeline_arch(component_architectures: list[str]) -> str:
    common: str = os.path.commonprefix(component_architectures).rstrip('_')
    if not common:
        raise ValueError(f'Component architectures share no prefix: {", ".join(component_architectures)}')
    return common


def build_pipeline_metadata(comps: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if len(comps) < 2:
        raise ValueError('A pipeline snapshot needs at least two comps')
    for key in ('src_repo', 'model'):
        values = {str(meta.get(key)) for meta in comps.values()}
        if len(values) != 1:
            raise ValueError(f'Components disagree on {key}: {", ".join(sorted(values))}')
    for comp, meta in comps.items():
        if not meta.get('arch'):
            raise ValueError(f'Component {comp} carries no arch tag')
    first: dict[str, Any] = next(iter(comps.values()))
    dtypes: list[str] = [meta['dtype'] for meta in comps.values()]
    return {
        'src_repo': first.get('src_repo'),
        'src_fmt': first.get('src_fmt'),
        'arch': pipeline_arch([meta['arch'] for meta in comps.values()]),
        'model': first['model'],
        'dtype': max(set(dtypes), key=dtypes.count),
        PIPELINE_COMPONENTS_KEY: dict(comps),
    }


def convert_pipeline(
    repo: str,
    comps: list[PipelineComponent],
    *,
    mag_dtype: DType,
    model: str,
    out: str | None = None,
    write_model_card: bool = False,
    model_card_path: str = 'model_card.md',
    card_only: bool = False,
) -> str:
    per_component: dict[str, dict[str, Any]] = {}
    tokenizer_numbytes: int = 0
    for comp in comps:
        metadata_c, tok_bytes = _component_metadata(repo, comp)
        metadata_c['model'] = model
        per_component[comp.comp] = metadata_c
        tokenizer_numbytes += tok_bytes
    metadata: dict[str, Any] = build_pipeline_metadata(per_component)
    entries: list[tuple[PipelineComponent, TensorPlan]] = [(comp, entry) for comp in comps for entry in comp.plan]
    total_bytes = sum(entry.numbytes for _, entry in entries)
    source_numbytes = sum(os.path.getsize(shard) for shard in dict.fromkeys(entry.shard for _, entry in entries))
    snap_file: str = out or f'{repo.split("/")[-1].lower()}-{mag_dtype.short_name}.mag'
    summary: str = ', '.join(f'{comp.comp} {len(comp.plan)} tensors' for comp in comps)

    if card_only:
        console.print(f'Planning {len(entries)} tensors ({fmt_bytes(total_bytes)}, {summary}) for {snap_file}, no weights written', style='dim')
        probe = SnapshotWriter(snap_file, metadata)
        for comp, entry in entries:
            probe.declare(comp.key(entry.mag_key), entry.shape, entry.dtype)
        written = _measure_snapshot(snap_file)
        if written is not None and written[0] != probe.blob_numbytes:
            console.print(
                f'{snap_file} holds a {fmt_bytes(written[0])} data section but this plan lays out {fmt_bytes(probe.blob_numbytes)}, so the card reports the plan',
                style='yellow',
            )
            written = None
        stats = SnapshotStats(
            repo=repo,
            snap_file=snap_file,
            mag_dtype=mag_dtype,
            tensor_count=probe.tensor_count,
            payload_numbytes=probe.payload_numbytes,
            blob_numbytes=probe.blob_numbytes,
            source_numbytes=source_numbytes,
            tokenizer_numbytes=tokenizer_numbytes,
            metadata_numbytes=written[1] if written is not None else None,
            file_numbytes=os.path.getsize(snap_file) if written is not None else None,
        )
    else:
        console.print(f'Writing {len(entries)} tensors ({fmt_bytes(total_bytes)}, {summary}) to {snap_file}', style='dim')
        start = time.perf_counter()
        with SnapshotWriter(snap_file, metadata) as snap:
            for comp, entry in entries:
                snap.declare(comp.key(entry.mag_key), entry.shape, entry.dtype)
            with Progress(
                TextColumn('{task.fields[name]}', style='cyan'),
                BarColumn(),
                TaskProgressColumn(),
                DownloadColumn(binary_units=True),
                TransferSpeedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                task = progress.add_task('convert', total=total_bytes, name='')
                for comp, entry in entries:
                    key: str = comp.key(entry.mag_key)
                    progress.update(task, name=f'{key[-38:]:<38}')
                    snap.write(key, lambda entry=entry: _load_one(entry))
                    progress.advance(task, entry.numbytes)
        stats = SnapshotStats(
            repo=repo,
            snap_file=snap_file,
            mag_dtype=mag_dtype,
            tensor_count=snap.tensor_count,
            payload_numbytes=snap.payload_numbytes,
            blob_numbytes=snap.blob_numbytes,
            source_numbytes=source_numbytes,
            tokenizer_numbytes=tokenizer_numbytes,
            metadata_numbytes=snap.metadata_numbytes,
            file_numbytes=os.path.getsize(snap_file),
            elapsed=time.perf_counter() - start,
        )

    if write_model_card or card_only:
        _write_pipeline_model_card(model_card_path, stats=stats, comps=comps, has_tokenizer=tokenizer_numbytes > 0)
        console.print(f'Model card saved to {model_card_path}', style='dim')
    _print_stats(stats)
    return snap_file


def build_arg_parser(description: str, *, known_models: Iterable[str] = ()) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    known = ', '.join(known_models)
    parser.add_argument(
        '--model', type=str, default=None, help=f'HF repo id, or a short name of a known model{f" ({known})" if known else ""}; prompts when omitted'
    )
    parser.add_argument('--out', type=str, default=None, help='Snapshot output path, defaults to <model>-<dtype>.mag in the working directory')
    parser.add_argument('--no-model-card', dest='model_card', action='store_false', help='Skip writing model_card.md')
    parser.set_defaults(model_card=True)
    parser.add_argument('--model-card-path', type=str, default='model_card.md', help='Output path for the generated model card')
    parser.add_argument(
        '--card-only',
        action='store_true',
        help='Write only the model card, no snapshot: sizes come from the conversion plan, or from the .mag already sitting at --out',
    )
    parser.add_argument('--dtype', type=str, default='bfloat16', choices=sorted(_MAG_DTYPE_NAMES.keys()), help='Data type for Magnetron tensors')
    return parser


def _short_name(repo: str) -> str:
    return repo.rsplit('/', 1)[-1]


def _print_models(models: list[str], header: str, *, numbered: bool = True) -> None:
    console.print(header, style='bold')
    for i, repo in enumerate(models, 1):
        console.print(f'  [cyan]{i}[/cyan]) {repo}' if numbered else f'  - {repo}')


def select_model(model: str | None, known_models: Iterable[str], *, family: str = '') -> str:
    models = list(known_models)
    if model is None:
        if not models:
            raise SystemExit('No model given, pass --model <hf-repo>')
        _print_models(models, 'Available models:')
        if not sys.stdin.isatty():
            raise SystemExit('No model given, pass --model with one of the models above')
        while True:
            try:
                choice = console.input(f'Select a model [1-{len(models)}, or a name]: ').strip()
            except EOFError, KeyboardInterrupt:
                console.print()
                raise SystemExit(1) from None
            if not choice:
                continue
            try:
                return select_model(choice, models, family=family)
            except SystemExit as e:
                console.print(str(e), style='red')
    if model.isdigit() and models:
        idx = int(model)
        if 1 <= idx <= len(models):
            return models[idx - 1]
        raise SystemExit(f'Model index {idx} out of range 1-{len(models)}')
    if model in models:
        return model
    key = model.lower().removeprefix(f'{family}-') if family else model.lower()
    sizes = {repo: _short_name(repo).lower().removeprefix(f'{family}-') if family else _short_name(repo).lower() for repo in models}
    exact = [repo for repo, size in sizes.items() if size == key or _short_name(repo).lower() == model.lower()]
    if len(exact) == 1:
        return exact[0]
    matches = [repo for repo, size in sizes.items() if size.startswith(key)]
    if len(matches) == 1:
        return matches[0]
    if matches:
        _print_models(matches, f'"{model}" is ambiguous, matching models:', numbered=False)
        raise SystemExit(f'Pick one of the models matching "{model}"')
    if '/' in model:
        return model
    if models:
        _print_models(models, 'Available models:')
    raise SystemExit(f'Unknown model "{model}"')
