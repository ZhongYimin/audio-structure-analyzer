"""批量预处理音频，产出「结构 + 后处理」合并 JSON。

离线批处理入口：用 ``pipeline.preprocess`` 逐首分析（allin1_infer 推理 +
Demucs 分轨）并跑全部后处理方案，把结果合并写进 ``<音频同名>.json``，
供下游消费端（如 UE 5.6 插件）直接读取，避免运行时现场推理。

用法：
    python examples/batch_preprocess.py path/to/songs
    python examples/batch_preprocess.py path/to/songs --device cuda
    python examples/batch_preprocess.py a.wav b.mp3 --force

不加 ``--force`` 时，已有同名 JSON 的音频会被跳过（纯复用，不重算）。
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audio_structure_analyzer import find_result, preprocess  # noqa: E402

AUDIO_EXTS = {".wav", ".mp3", ".flac"}


def auto_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def collect(paths) -> list[Path]:
    """展开输入：目录递归取音频文件，文件原样保留（过滤扩展名）。"""
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(q for q in p.rglob("*") if q.suffix.lower() in AUDIO_EXTS))
        elif p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            out.append(p)
        else:
            print(f"[batch] 跳过（不是音频/目录）：{p}", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="批量预处理音频，产出结构 + 后处理 JSON")
    ap.add_argument("paths", nargs="+", help="音频文件或目录（目录会递归扫描）")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--force", action="store_true", help="已有 JSON 也重新分析")
    args = ap.parse_args(argv)

    tracks = collect(args.paths)
    if not tracks:
        print("[batch] 没有找到可处理的音频", flush=True)
        return 1

    device = auto_device() if args.device == "auto" else args.device
    print(f"[batch] 共 {len(tracks)} 首，设备={device}，force={args.force}", flush=True)

    ok = failed = skipped = 0
    for i, w in enumerate(tracks, 1):
        print(f"\n[{i}/{len(tracks)}] {w.name}", flush=True)

        if find_result(w) is not None and not args.force:
            skipped += 1
            print("  已有结果 JSON，跳过（--force 可重算）", flush=True)
            continue

        t0 = time.time()
        try:
            result = preprocess(w, device=device, force=args.force)
        except Exception as e:  # 单首失败不影响整批
            print(f"  FAILED ({time.time() - t0:.1f}s): {e}", flush=True)
            failed += 1
            continue

        ok += 1
        print(
            f"  OK  BPM={result.bpm}  {len(result.segments)} 段  "
            f"后处理={list(result.postprocess.keys())}  用时 {time.time() - t0:.1f}s",
            flush=True,
        )

    print(f"\n[batch] 完成：成功 {ok}，跳过 {skipped}，失败 {failed}", flush=True)
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
