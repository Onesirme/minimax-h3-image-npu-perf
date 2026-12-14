"""Exercise launcher argument handling and exec boundary without NPU allocation."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import launch


class Launcher(unittest.TestCase):
    def test_vae_fusion(self):
        for env, expected in (({}, "1"), ({"H3_VAE_SPLIT_LINEAR": "1"}, "1"),
                              ({"H3_VAE_SPLIT_LINEAR": "0"}, "0"), ({"H3_VAE_FUSION": "0"}, "0"),
                              ({"H3_DEVICES": "1", "H3_VAE_FUSION": "1"}, "0"), ({"H3_DEVICES": "4"}, "0")):
            with patch.dict(os.environ, env, clear=True), patch("builtins.print"), \
                    patch.object(sys, "argv", ["launch.py", "--dry-run"]):
                launch.main()
                self.assertEqual(os.environ["H3_VAE_FUSION"], expected)
        with patch.dict(os.environ, {"H3_VAE_FUSION": "yes"}, clear=True), patch.object(sys, "stderr"), \
                patch.object(sys, "argv", ["launch.py", "--dry-run"]), self.assertRaises(SystemExit) as exc:
            launch.main()
        self.assertEqual(exc.exception.code, 2)

    def test_vae_full_batch(self):
        for env, expected in (({}, "1"), ({"H3_VAE_FULL_BATCH": "0"}, "0"),
                              ({"H3_VAE_FUSION": "1", "H3_VAE_FULL_BATCH": "1"}, "1"),
                              ({"H3_VAE_FUSION": "0", "H3_VAE_FULL_BATCH": "1"}, "0"),
                              ({"H3_VAE_SPLIT_LINEAR": "0"}, "0"), ({"H3_DEVICES": "1"}, "0")):
            with patch.dict(os.environ, env, clear=True), patch("builtins.print"), (
                    patch.object(sys, "argv", ["launch.py", "--dry-run"])):
                launch.main()
                self.assertEqual(os.environ["H3_VAE_FULL_BATCH"], expected)
        with patch.dict(os.environ, H3_VAE_FULL_BATCH="2", clear=True), patch.object(sys, "stderr"), (
                patch.object(sys, "argv", ["launch.py", "--dry-run"])), self.assertRaises(SystemExit):
            launch.main()

    def test_placement_flags(self):
        for env, expected in [({}, "1"),
                              ({"H3_NZ": "0"}, "0"), ({"H3_DEVICES": "1"}, "0")]:
            env.update(H3_WAVE="1", H3_ADALN_HOST="1", H3_REPLICATE="1")
            with patch.dict(os.environ, env, clear=True), patch.object(launch, "visible_count", return_value=2), \
                    patch.object(sys, "argv", ["launch.py", "--dry-run"]):
                launch.main()
                for flag in ("H3_ADALN_HOST", "H3_REPLICATE"):
                    self.assertEqual(os.environ[flag], expected)

    def test_command(self):
        with tempfile.TemporaryDirectory(prefix="model with spaces ") as name:
            (Path(name) / "model_index.json").write_text('{"_class_name":"MiniMaxH3ImagePipeline"}')
            (Path(name) / "text_encoder").mkdir()
            for devices in (1, 2, 4, 8):
                with patch.dict(os.environ, {}, clear=True), patch.object(launch, "visible_count", return_value=devices), \
                        patch.object(sys, "argv", ["launch.py", "--model-dir", name]), patch.object(os, "execv") as run, patch("plugin.ascendc_runtime.load") as load, patch("plugin.catlass_fc1.load") as load_fc1, \
                        patch("plugin.catlass_qkv.load") as load_qkv, patch("plugin.vae_ascendc.load") as load_vae, \
                        patch("plugin.direct_png._library") as png:
                    launch.main()
                    self.assertEqual(load.called, devices >= 2)
                    self.assertEqual(load_fc1.called, devices >= 2)
                    self.assertEqual(os.environ["H3_CATLASS_QKV_PACK"], "1" if devices >= 2 else "0")
                    if devices >= 2:
                        load_qkv.assert_called_once_with(build=True)
                        load_vae.assert_called_once_with(build=True)
                    else:
                        load_qkv.assert_not_called()
                        load_vae.assert_not_called()
                    png.assert_not_called()
                    command = run.call_args.args[1]
                    self.assertEqual(command[2:5], ["serve", str(Path(name).absolute()), "--omni"])
                    self.assertEqual(command[command.index("--port")+1], "8000")
                    self.assertEqual(os.environ["H3_RECIPE_PORT"], "1")
                    self.assertEqual(os.environ["H3_HOST_LAYERS"], "0")
                    self.assertEqual(os.environ["H3_VISION_HOST"], "1" if devices >= 2 else "0")
                    self.assertEqual(os.environ["H3_NZ"], "1" if devices >= 2 else "0")
                    self.assertEqual(os.environ["H3_PIN"], "1" if devices >= 2 else "0")
                    self.assertEqual(os.environ["H3_PREFETCH"], "1" if devices >= 2 else "0")
                    self.assertEqual(os.environ["H3_REDUCE_CHUNKS"], "12" if devices >= 2 else "1")
                    self.assertEqual(os.environ["H3_CHAIN"], "1" if devices >= 2 else "0")
                    for key in ("H3_LASER_IO", "H3_DIT_ROPE", "H3_QKV_PIPE", "H3_QKV_PACK_FUSE", "H3_GATE_PAD", "H3_GATE_OVERLAP"):
                        self.assertEqual(os.environ[key], "1" if devices >= 2 else "0")
                    self.assertEqual(os.environ["H3_WAVE"], "3" if devices >= 2 else "1")
                    self.assertEqual(os.environ["H3_PAIR_TEXT"], "0")
                    self.assertEqual(os.environ["H3_SP_HALF"], "0")
                    self.assertEqual(os.environ["H3_CATLASS_FC1_SWIGLU"], "1" if devices >= 2 else "0")
                    self.assertEqual(os.environ["H3_CMO_PREFETCH"], "0")
                    self.assertNotIn("HCCL_OP_EXPANSION_MODE", os.environ)
                    self.assertEqual(os.environ["H3_FUSED_PNG"], "0")
                    for flag in ("H3_FULL_WAIT", "H3_RGB_SHM", "H3_VAE_P2P"):
                        self.assertEqual(os.environ[flag], "1" if devices >= 2 else "0")
                    self.assertEqual(os.environ["H3_WAVE_WAIT_MS"], "250")
                    for flag in ("H3_ADALN_HOST", "H3_DIRECT_PNG", "H3_ASYNC_POSTPROC", "H3_ASCENDC"):
                        self.assertEqual(os.environ[flag], "1" if devices >= 2 else "0")
                    self.assertEqual(os.environ["H3_REPLICATE"], "0")
                    self.assertNotIn("TASK_QUEUE_ENABLE", os.environ)
                    if devices >= 2:
                        self.assertEqual(command[-4:], ["--max-num-seqs", "3", "--request-batch-max-wait-ms", "250"])
                    else:
                        self.assertNotIn("--request-batch-max-wait-ms", command)
                    self.assertEqual(os.getenv("MINDIE_SD_FA_TYPE"),
                                     "ascend_laser_attention" if devices >= 2 else None)
                    self.assertEqual(os.environ["H3_TILE_CHUNK"], "32" if devices >= 2 else "0")
                    self.assertEqual(os.environ["H3_TILE_BATCH"], "8" if devices >= 2 else "1")
                    self.assertEqual(os.environ["H3_VAE_SPLIT_LINEAR"], "1" if devices >= 2 else "0")
                    self.assertEqual(command[command.index("--num-gpus")+1], str(min(devices, 2)))
                    self.assertTrue(Path(os.environ["PYTHONPATH"], "h3_a3.py").exists())
                    self.assertFalse(any("quantization" in opt for opt in command))

    def test_pod_overrides(self):
        flags = ("H3_ADALN_HOST", "H3_DIRECT_PNG", "H3_ASYNC_POSTPROC", "H3_ASCENDC")
        for env in (dict.fromkeys(flags, "0"), {"H3_DEVICES": "4"}, {"H3_DEVICES": "1"}):
            with patch.dict(os.environ, env, clear=True), patch("builtins.print"), (
                    patch.object(sys, "argv", ["launch.py", "--dry-run"])):
                launch.main()
                for key in flags:
                    self.assertEqual(os.environ[key], "0")
        with patch.dict(os.environ, H3_ASYNC_POSTPROC="2", clear=True), patch.object(sys, "stderr"), (
                patch.object(sys, "argv", ["launch.py", "--dry-run"])), self.assertRaises(SystemExit):
            launch.main()

    def test_gate_overlap_controls(self):
        for env in ({"H3_GATE_OVERLAP": "0"}, {"H3_REDUCE_CHUNKS": "1"}, {"H3_GATE_PAD": "0"},
                    {"H3_CHAIN": "0"}, {"H3_DEVICES": "4"}):
            with self.subTest(env=env), patch.dict(os.environ, {"H3_GATE_OVERLAP": "1", **env}, clear=True), \
                    patch.object(launch, "visible_count", return_value=2), patch("builtins.print"), \
                    patch.object(sys, "argv", ["launch.py", "--dry-run"]):
                launch.main()
                self.assertEqual(os.environ["H3_GATE_OVERLAP"], "0")

    def test_vae_split_linear_override(self):
        for devices, flag, expected in ((2, "0", "0"), (2, "1", "1"), (4, "1", "0")):
            with self.subTest(devices=devices, flag=flag), patch.dict(
                os.environ, {"H3_VAE_SPLIT_LINEAR": flag}, clear=True
            ), patch.object(sys, "argv", ["launch.py", "--dry-run", "--devices", str(devices)]), \
                    patch("builtins.print"):
                launch.main()
                self.assertEqual(os.environ["H3_VAE_SPLIT_LINEAR"], expected)

    def test_dual_die_controls(self):
        for env, expected in [({"H3_PACK": "0", "H3_TILE_CHUNK": "0"}, "0"),
                              ({"H3_TILE_CHUNK": "17"}, "17"),
                              ({"H3_DEVICES": "4"}, "0")]:
            with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", ["launch.py", "--dry-run"]), \
                    patch("builtins.print") as log:
                launch.main()
                self.assertEqual(os.environ["H3_TILE_CHUNK"], expected)
                self.assertIn("--num-gpus " + env.get("H3_DEVICES", "2"), log.call_args.args[0])
        for env in ({"H3_PACK": "yes"}, {"H3_TILE_CHUNK": "257"}, {"H3_TILE_CHUNK": "-2"},
                    {"H3_TILE_BATCH": "0"}, {"H3_TILE_BATCH": "33"}, {"H3_NZ": "bad"},
                    {"H3_CATLASS_QKV_PACK": "2"}, {"H3_LASER": "2"}, {"H3_PIN": "3"}, {"H3_PREFETCH": "3"},
                    {"H3_VAE_SPLIT_LINEAR": "2"}, {"H3_VAE_SPLIT_LINEAR": ""}):
            with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", ["launch.py", "--dry-run"]), \
                    patch.object(sys, "stderr"), self.assertRaises(SystemExit) as exc:
                launch.main()
            self.assertEqual(exc.exception.code, 2)

    def test_native_attention_and_explicit_override(self):
        for env, expected in (({"H3_LASER": "0"}, None),
                              ({"MINDIE_SD_FA_TYPE": "fused_attn_score"}, "fused_attn_score")):
            with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", ["launch.py", "--dry-run"]):
                launch.main()
                self.assertEqual(os.getenv("MINDIE_SD_FA_TYPE"), expected)
                self.assertEqual(os.environ["H3_LASER_IO"], "0")

    def test_quota(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(launch, "visible_count", return_value=2), \
                patch.object(sys, "argv", ["launch.py", "--devices", "4"]), patch.object(os, "execv") as run:
            with self.assertRaises(SystemExit) as exc:
                launch.main()
            self.assertEqual(exc.exception.code, 2)
            run.assert_not_called()

    def test_wave_overrides(self):
        for extra, wait in (({}, 80), ({"H3_WAVE_WAIT_MS": "0"}, 0)):
            env = dict(H3_WAIT_MS="80", H3_PAIR_TEXT="1", **extra)
            with patch.dict(os.environ, env, clear=True), patch("builtins.print") as log, (
                    patch.object(sys, "argv", ["launch.py", "--dry-run"])):
                launch.main()
                self.assertIn(f"--max-num-seqs 3 --request-batch-max-wait-ms {wait}", log.call_args.args[0])
                self.assertEqual(os.environ["H3_PAIR_TEXT"], "1")

    def test_pad_and_ascendc_defaults(self):
        for env, expected in (({}, "1010"), ({"H3_NZ": "0"}, "0010"),
                              ({"H3_ASCENDC": "0"}, "1000"), ({"H3_DEVICES": "1"}, "0000"),
                              ({"H3_ASCENDC_GATE": "1", "H3_ASCENDC_UNPACK": "1",
                                "H3_ASCENDC_PACK": "0", "H3_PAD_256": "0"}, "0101")):
            with patch.dict(os.environ, env, clear=True), patch("builtins.print"), (
                    patch.object(sys, "argv", ["launch.py", "--dry-run"])):
                launch.main()
                names = ("PAD_256", "ASCENDC_GATE", "ASCENDC_PACK", "ASCENDC_UNPACK")
                self.assertEqual("".join(os.environ["H3_" + k] for k in names), expected)

    def test_catlass_qkv_dependencies(self):
        for key in ("H3_CATLASS_QKV_PACK", "H3_ASCENDC_PACK", "H3_LASER", "H3_ASCENDC"):
            with patch.dict(os.environ, {key: "0"}, clear=True), patch("builtins.print"), (
                    patch.object(sys, "argv", ["launch.py", "--dry-run"])):
                launch.main()
                self.assertEqual(os.environ["H3_CATLASS_QKV_PACK"], "0")

    def test_chunk_choices(self):
        for count in (1, 2, 3, 4, 6, 8, 12):
            with patch.dict(os.environ, {"H3_REDUCE_CHUNKS": str(count)}, clear=True), (
                    patch.object(sys, "argv", ["launch.py", "--dry-run"])), patch("builtins.print"):
                launch.main()
                self.assertEqual(os.environ["H3_REDUCE_CHUNKS"], str(count))

    def test_wave_config(self):
        for wave in (2, 3, 4, 5):
            with self.subTest(wave=wave), patch.dict(os.environ, {"H3_WAVE": str(wave)}, clear=True), \
                    patch.object(sys, "argv", ["launch.py", "--dry-run"]), patch("builtins.print") as log:
                launch.main()
                self.assertIn(f"--max-num-seqs {wave} --request-batch-max-wait-ms 250", log.call_args.args[0])
                self.assertEqual(os.environ["H3_HOST_LAYERS"], "0")
                self.assertEqual(os.environ["H3_REDUCE_CHUNKS"], "12")
                for flag in ("VISION_HOST", "ADALN_HOST", "CHAIN", "GATE_PAD", "GATE_OVERLAP",
                             "DIT_ROPE", "QKV_PIPE", "QKV_PACK_FUSE", "LASER_IO", "VAE_FUSION",
                             "VAE_FULL_BATCH", "DIRECT_PNG", "FAST_JSON", "ASYNC_POSTPROC"):
                    self.assertEqual(os.environ["H3_" + flag], "1", flag)
        for env in ({"H3_WAVE":"0"}, {"H3_WAVE":"6"}, {"H3_WAVE":"2","H3_DEVICES":"1"}, {"H3_WAIT_MS":"-1"}, {"H3_WAVE_WAIT_MS":"501"},
                    {"H3_REDUCE_CHUNKS":"5"}, {"H3_ASCENDC":"2"}, {"H3_PAIR_TEXT":"bad"}, {"H3_CHAIN":"-1"},
                    {"H3_NZ":"0","H3_REDUCE_CHUNKS":"2"}, {"H3_LASER_IO":"9"}, {"H3_DIT_ROPE":"bad"},
                    {"H3_QKV_PACK_FUSE":"2"}, {"H3_QKV_PIPE":"2"}, {"H3_GATE_PAD":"bad"}, {"H3_GATE_OVERLAP":"bad"}):
            with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", ["launch.py", "--dry-run"]), \
                    patch.object(sys, "stderr"), self.assertRaises(SystemExit):
                launch.main()

    def test_explicit_port(self):
        with patch.dict(os.environ, {"PORT": "1234"}, clear=True), \
                patch.object(sys, "argv", ["launch.py", "--dry-run", "--port=9000"]), \
                patch.object(os, "execv") as run, patch("builtins.print") as log:
            launch.main()
            self.assertIn("--port 9000", log.call_args.args[0])
            self.assertEqual(os.environ["H3_RECIPE_PORT"], "0")
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
