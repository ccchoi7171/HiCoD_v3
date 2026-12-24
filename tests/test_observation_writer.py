"""Full timeline RGB observation writer and its restart/publish contract."""

import errno
import fcntl
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import av
import torch
import yaml
from ltx_core.types import VIDEO_SCALE_FACTORS

from models.ltx import align_frames
from training.observation import encode_active_crops, read_active_crops
from training.stage1.sampling import sample_draw_mask
from training.stage2 import cache_observations as writer


class TinyEncoder:
    device = torch.device("cpu")
    scale_factors = VIDEO_SCALE_FACTORS

    def __init__(self):
        self.input = None
        self.tiling = None

    def encode_video(self, video, *, tiling_config):
        self.input, self.tiling = video, tiling_config
        return video[:, :1, ::8, ::32, ::32].expand(-1, 128, -1, -1, -1).bfloat16().contiguous()


def _source(sample_id, frames=9, subset="longvideos"):
    paths = {
        "video": f"dataset/videos/{subset}/{sample_id}.mp4",
        "gt": f"cache/videos/{subset}/{sample_id}.pt",
        "condition": f"cache/captions/{subset}/{sample_id}.pt",
    }
    return {
        "sample_id": sample_id,
        "frames": frames,
        "paths": paths,
        "stamps": {k: [42, 1] for k in paths},
    }


class ObservationWriterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mask = yaml.safe_load(Path("configs/stage1.yaml").read_text())["spatial_mask"]

    def test_three_distinct_masks_are_deterministic_across_restarts(self):
        for i in range(32):
            source = _source(f"video-{i}")
            slots = writer.make_slots(source, self.mask, 1729, "fixture")
            self.assertEqual([s["index"] for s in slots], [0, 1, 2])
            self.assertEqual(len({tuple(s["bbox_latent"]) for s in slots}), 3)
            self.assertEqual(len({s["identity"] for s in slots}), 3)
            self.assertEqual(slots, writer.make_slots(source, self.mask, 1729, "fixture"))
            for slot in slots:
                self.assertEqual(slot["bbox_pixel"], [32 * edge for edge in slot["bbox_latent"]])

    def test_original_long_slot_identities_survive_the_short_producer(self):
        slots = writer.make_slots(_source("video-0"), self.mask, 1729, "fixture")
        self.assertEqual([slot["identity"] for slot in slots], [
            "9314cb5265adbce8ffe6cd7babf4556995fb9fe53f1b6c43869b998fa2d14647",
            "dc9ba19d9bc40df7da7e44901fd0db410eb9d5cd4299da05f492e5ac7725a0ff",
            "a4133b6e28ff72162b616cd07ed7ce6ffa8b8bff96ab6982e9083f967f14c497",
        ])

    def test_short_sets_replay_stage1_epoch_masks_and_resample_duplicate_boxes(self):
        for sid in ("short-normal", "short82"):
            src = _source(sid, 121, "121f")
            slots = writer.make_slots(src, self.mask, 1729, "fixture", subset="121f")
            boxes = [slot["bbox_latent"] for slot in slots]
            self.assertEqual(len(set(map(tuple, boxes))), 3)
            for epoch, slot in enumerate(slots):
                reference = sample_draw_mask(f"1729/{epoch}/121f/{sid}", 0, self.mask, distinct_repeats=False)
                if reference["bbox_latent"] in boxes[:epoch]:
                    self.assertEqual((sid, epoch), ("short82", 2))
                else:
                    self.assertEqual(slot["bbox_latent"], reference["bbox_latent"])
                self.assertTrue(slot["path"].startswith(f"shards/epoch_{epoch + 1:02d}/"))

    def test_short_rgb_and_stage1_latents_replay_yuv_decode_and_all_256_byte_values(self):
        ids = tuple(range(16))
        box = [0, 32, 64, 64]
        metadata = {"canvas_size": [64, 64], "bbox_pixel": box, "bbox_latent": [0, 1, 2, 2], "sample_id": "clip"}
        encoder = TinyEncoder()
        frame = torch.arange(64 * 64 * 3).remainder(256).byte().reshape(64, 64, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.mp4"
            with av.open(str(path), mode="w") as output:
                stream = output.add_stream("libx264", rate=24)
                stream.codec_context.width = stream.codec_context.height = 64
                stream.codec_context.pix_fmt = "yuv420p"
                stream.options = {"crf": "15", "preset": "ultrafast"}
                for i in range(121):
                    for packet in stream.encode(av.VideoFrame.from_ndarray((frame + i).numpy(), format="rgb24")):
                        output.mux(packet)
                for packet in stream.encode():
                    output.mux(packet)
            crops = read_active_crops(path, metadata, ids, 16, fixed_length=True)
            with patch.object(writer, "CANVAS", 64):
                rgb = writer.read_source_rgb(path, 121, subset="121f")
                visible = writer.read_source_rgb(path, 121, box, subset="121f")
            self.assertTrue(torch.equal(visible.permute(0, 3, 1, 2), crops[0].pixels))
            expected = encode_active_crops(encoder, crops, metadata)
            native_input = encoder.input
            actual = writer.encode_crop(encoder, rgb, box, subset="121f")
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(encoder.input, native_input))
            self.assertIsNone(encoder.tiling)

        # Stage 1 uses reciprocal multiplication on bytes, including the BF16 rounding case at 127.
        rgb = frame.expand(121, -1, -1, -1)
        writer.encode_crop(encoder, rgb, [0, 0, 64, 64], subset="121f")
        expected = rgb.permute(3, 0, 1, 2).unsqueeze(0).float().mul_(1.0 / 255).sub_(0.5).div_(0.5)
        self.assertEqual(rgb[0].unique().numel(), 256)
        self.assertTrue(torch.equal(encoder.input, expected))

    def test_short_catalog_and_resume_publish_three_full_16_latent_slots(self):
        source = _source("short", 121, "121f")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            path.write_text(json.dumps([source]))
            self.assertEqual(writer.read_catalog(path, "121f"), [source])
            with self.assertRaisesRegex(ValueError, "unexpected"):
                writer.read_catalog(path, "longvideos")
            path.write_text(json.dumps([{**source, "frames": 120}]))
            with self.assertRaisesRegex(ValueError, "121 RGB frames"):
                writer.read_catalog(path, "121f")

            def encode(_, __, bbox, *, subset):
                self.assertEqual(subset, "121f")
                x, y, right, bottom = bbox
                return torch.ones((128, 16, (bottom - y) // 32, (right - x) // 32), dtype=torch.bfloat16)

            root = Path(tmp) / "sources"
            with patch.object(writer, "decode_video") as decode, patch.object(writer, "encode_crop", side_effect=encode):
                args = (root, [source], self.mask, 1729, "vae", TinyEncoder())
                self.assertEqual(writer.materialize(*args, subset="121f", max_new_slots=1)["state"], "paused")
                before = next(root.rglob("*.pt"))
                original = before.stat()
                state = writer.materialize(*args, subset="121f")
                self.assertEqual((state["state"], state["completed_slots"], state["total_videos"]), ("complete", 3, 1))
                decode.assert_called_with(source, "121f")
                self.assertEqual(before.stat().st_ino, original.st_ino)
                self.assertEqual(before.stat().st_mtime_ns, original.st_mtime_ns)
                self.assertEqual(writer.materialize(*args, subset="121f")["new_slots"], 0)
            row = json.loads((root / "manifest.jsonl").read_text())
            self.assertEqual((row["subset"], row["num_frames"]), ("121f", 121))
            for slot in row["slots"]:
                tensor = torch.load(root / slot["path"], weights_only=True)
                self.assertEqual(tensor["slot"], slot["index"])
                self.assertEqual(tensor["latents"].shape[1], 16)
                self.assertEqual(tensor["valid_latent_frames"], 16)

    def test_cropped_rgb_padding_tiles_and_valid_ids_match_inference(self):
        rng = torch.Generator().manual_seed(41)
        for count in (17, 121, 128, 137, 190):
            with self.subTest(frames=count):
                rgb = torch.randint(256, (count, 64, 96, 3), dtype=torch.uint8, generator=rng)
                box = (32, 0, 96, 32)
                encoder = TinyEncoder()
                actual = writer.encode_crop(encoder, rgb, box)
                observed, _ = align_frames(rgb[:, :32, 32:96].permute(0, 3, 1, 2).contiguous(), 8, "pad")
                expected = observed.permute(1, 0, 2, 3)[None].float().div_(127.5).sub_(1).bfloat16()
                self.assertTrue(torch.equal(encoder.input, expected))
                if expected.shape[2] > 128:
                    self.assertEqual(
                        (
                            encoder.tiling.frames.tile_size,
                            encoder.tiling.frames.overlap,
                        ),
                        (128, 40),
                    )
                else:
                    self.assertIsNone(encoder.tiling)
                valid = 1 + (count - 1) // 8
                self.assertEqual(tuple(actual.shape), (128, valid, 1, 2))
                self.assertTrue(actual.is_contiguous())
                self.assertTrue(torch.equal(actual[0], expected[0, 0, :count:8, ::32, ::32]))
                rgb[:, 32:].fill_(211)
                rgb[:, :, :32].zero_()
                self.assertTrue(torch.equal(writer.encode_crop(encoder, rgb, box), actual))

    def test_decode_preserves_rgb_presentation_order_and_original_stamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.mp4"
            rgb = torch.stack([torch.full((768, 768, 3), 31 * i, dtype=torch.uint8) for i in range(5)])
            with av.open(str(path), mode="w") as output:
                stream = output.add_stream("libx264rgb", rate=24)
                stream.codec_context.width = stream.codec_context.height = 768
                stream.codec_context.pix_fmt = "rgb24"
                stream.options = {"crf": "0", "preset": "ultrafast"}
                for frame in rgb:
                    for packet in stream.encode(av.VideoFrame.from_ndarray(frame.numpy(), format="rgb24")):
                        output.mux(packet)
                for packet in stream.encode():
                    output.mux(packet)
            source = _source("synthetic", frames=5)
            source["stamps"] = {role: writer._stamp(path) for role in source["paths"]}
            with patch.object(writer, "project_path", return_value=path):
                self.assertTrue(torch.equal(writer.decode_video(source), rgb))
                for role in ("video", "gt", "condition"):
                    with self.subTest(role=role):
                        source["stamps"][role][0] += 1
                        with self.assertRaisesRegex(ValueError, "changed"):
                            writer.decode_video(source)
                        source["stamps"][role][0] -= 1

    def test_only_transient_io_failures_retry_once(self):
        transient = OSError(errno.ESTALE, "stale file handle")
        with patch.object(writer.time, "sleep"):
            operation = Mock(side_effect=[transient, 7])
            self.assertEqual(writer._retry_io(operation, "observation", "data"), 7)
            self.assertEqual(operation.call_count, 2)
            operation = Mock(side_effect=OSError(errno.ENOSPC, "full"))
            with self.assertRaises(OSError):
                writer._retry_io(operation, "observation", "data")
            operation.assert_called_once()

    def test_stops_after_one_slot_and_resumes_without_overwriting(self):
        encoder = TinyEncoder()
        sources = [_source("one"), _source("two")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(
                writer,
                "decode_video",
                return_value=torch.zeros((9, 768, 768, 3), dtype=torch.uint8),
            ) as decode:

                def run(limit=None):
                    return writer.materialize(
                        root,
                        sources,
                        self.mask,
                        1729,
                        "fixture",
                        encoder,
                        max_new_slots=limit,
                    )

                (root / "STOP").touch()
                self.assertEqual(run()["state"], "paused")
                decode.assert_not_called()
                (root / "STOP").unlink()
                paused = run(1)
                self.assertEqual(
                    (
                        paused["state"],
                        paused["completed_slots"],
                        paused["completed_videos"],
                    ),
                    ("paused", 1, 0),
                )
                self.assertFalse((root / "manifest.jsonl").exists())
                self.assertEqual((root / "manifest.partial.jsonl").read_text(), "")
                slot_path = next(root.glob("shards/*/*.pt"))
                stamp = slot_path.stat()
                run(2)
                self.assertEqual(len((root / "manifest.partial.jsonl").read_text().splitlines()), 1)
                finished = run()
                self.assertEqual(
                    (
                        finished["state"],
                        finished["completed_slots"],
                        finished["completed_videos"],
                    ),
                    ("complete", 6, 2),
                )
                self.assertEqual(decode.call_count, 3)
                final = root / "manifest.jsonl"
                rows = [json.loads(line) for line in final.read_text().splitlines()]
                self.assertEqual([row["id"] for row in rows], ["one", "two"])
                self.assertFalse((root / "manifest.partial.jsonl").exists())
                self.assertEqual(slot_path.stat().st_mtime_ns, stamp.st_mtime_ns)
                self.assertEqual(slot_path.stat().st_ino, stamp.st_ino)
                self.assertEqual(run()["new_slots"], 0)
                self.assertEqual(decode.call_count, 3)
                self.assertEqual(len(list(root.glob("shards/*/*.pt"))), 6)
                with self.assertRaisesRegex(ValueError, "differ"):
                    writer.materialize(root, sources, self.mask, 1728, "fixture", encoder)

    def test_corrupt_slot_kept_for_inspection_and_duplicate_run_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = [_source("fixture")]
            with (root / ".writer.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, "already holds"):
                    writer.materialize(root, sources, self.mask, 1729, "fixture", TinyEncoder())
            with patch.object(
                writer,
                "decode_video",
                return_value=torch.zeros((9, 768, 768, 3), dtype=torch.uint8),
            ):
                writer.materialize(
                    root,
                    sources,
                    self.mask,
                    1729,
                    "fixture",
                    TinyEncoder(),
                    max_new_slots=1,
                )
            path = next(root.glob("shards/*/*.pt"))
            torch.save({"identity": "corrupted-slot"}, path)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                writer.materialize(root, sources, self.mask, 1729, "fixture", TinyEncoder())
            self.assertEqual(torch.load(path, weights_only=True), {"identity": "corrupted-slot"})
            self.assertEqual(json.loads((root / "status.json").read_text())["state"], "failed")
            self.assertFalse((root / "manifest.jsonl").exists())
