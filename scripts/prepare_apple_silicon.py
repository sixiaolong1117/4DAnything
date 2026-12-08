"""Prepare a portable copy of the pinned SAM 3D Objects submodule."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "third_party" / "sam-3d-objects" / "sam3d_objects"
DESTINATION = ROOT / ".sam3d-portable" / "sam3d_objects"
TDFY = Path("model/backbone/tdfy_dit")


def edit(root, file, *replacements):
    source = root / file
    code = source.read_text()
    for old, new in replacements:
        if old not in code:
            raise ValueError(f"SAM 3D Objects source has changed in {file}: {old}")
        code = code.replace(old, new)
    source.write_text(code)


def main():
    if not SOURCE.is_dir():
        raise SystemExit("Initialize the SAM 3D Objects submodule before preparing the portable runtime.")

    with TemporaryDirectory(prefix="a4d-sam3d-", dir=ROOT) as tmp:
        root = Path(tmp) / "sam3d_objects"
        shutil.copytree(SOURCE, root, ignore=shutil.ignore_patterns("__pycache__"))

        edit(root, "pipeline/inference_pipeline.py",
             ('logger.info(f"Actually using GPU: {torch.cuda.current_device()}")',
              'logger.info(f"Inference device: {self.device}")'),
             ("        with self.device:\n            self.decode_formats",
              '        with torch.device("cpu"):\n            self.decode_formats'),
             ('load_file(ckpt_path, device="cuda")', 'load_file(ckpt_path, device="cpu")'),
             ("    def init_slat_decoder_mesh(\n"
              "        self, slat_decoder_mesh_config_path, slat_decoder_mesh_ckpt_path\n    ):\n",
              "    def init_slat_decoder_mesh(\n"
              "        self, slat_decoder_mesh_config_path, slat_decoder_mesh_ckpt_path\n    ):\n"
              "        if slat_decoder_mesh_config_path is None:\n            return None\n"),
             ('from safetensors.torch import load_file', 'from safetensors.torch import load_file\n'
              'from anything4d.runtime import inference_autocast'),
             (
                 '            return self.instantiate_and_load_from_pretrained(\n'
                 '                conf["module"]["condition_embedder"]["backbone"],',
                 '            backbone = conf["module"]["condition_embedder"]["backbone"]\n'
                 '            for embedder, _ in backbone.get("embedder_list", []):\n'
                 '                if embedder.get("_target_") == "sam3d_objects.model.backbone.dit.embedder.dino.Dino":\n'
                 '                    # The strict SAM 3D checkpoint load supplies all DINO weights.\n'
                 '                    embedder["backbone_kwargs"] = {\n'
                 '                        **(embedder.get("backbone_kwargs") or {}), "pretrained": False,\n'
                 '                    }\n'
                 '            return self.instantiate_and_load_from_pretrained(\n'
                 '                backbone,',
             ),
             ('torch.autocast(device_type="cuda", dtype=self.shape_model_dtype)',
              'inference_autocast(self.device, self.shape_model_dtype)'),
             ('torch.autocast(device_type="cuda", dtype=self.dtype)',
              'inference_autocast(self.device, self.dtype)'))

        edit(root, "pipeline/inference_pipeline_pointmap.py",
             ('from PIL import Image', 'from PIL import Image\nfrom anything4d.runtime import inference_autocast'),
             ('torch.autocast(device_type="cuda", dtype=self.dtype)',
              'inference_autocast(self.device, self.dtype)'),
             ('self._clip_pointmap(points_tensor, loaded_mask)',
              'self._clip_pointmap(points_tensor, loaded_mask.to(points_tensor.device))'))
        edit(root, "model/io.py",
             ('            weights_only=False,\n        )\n    elif os.path.isdir(checkpoint_path)',
              '            weights_only=True,\n            mmap=True,\n        )\n    elif os.path.isdir(checkpoint_path)'))

        edit(root, TDFY / "modules/sparse/basic.py",
             ("from spconv.pytorch import SparseConvTensor as SparseTensorData",
              "from anything4d.external.sparse_torch import SparseConvTensor as SparseTensorData"),
             (
                 "            new_data = SparseTensorData(\n"
                 "                self.data.features.reshape(self.data.features.shape[0], -1),\n"
                 "                self.data.indices,\n"
                 "                self.data.spatial_shape,\n"
                 "                self.data.batch_size,\n"
                 "                self.data.grid,\n"
                 "                self.data.voxel_num,\n"
                 "                self.data.indice_dict,\n"
                 "            )\n"
                 "            new_data._features = feats\n"
                 "            new_data.benchmark = self.data.benchmark\n"
                 "            new_data.benchmark_record = self.data.benchmark_record\n"
                 "            new_data.thrust_allocator = self.data.thrust_allocator\n"
                 "            new_data._timer = self.data._timer\n"
                 "            new_data.force_algo = self.data.force_algo\n"
                 "            new_data.int8_scale = self.data.int8_scale\n"
                 "            if coords is not None:\n"
                 "                new_data.indices = coords",
                 "            if coords is None or coords is self.data.indices:\n"
                 "                new_data = self.data.replace_feature(feats)\n"
                 "            else:\n"
                 "                new_data = SparseTensorData(feats, coords, self.data.spatial_shape, self.data.batch_size)",
             ))
        edit(root, TDFY / "modules/sparse/conv/conv_spconv.py",
             ("import spconv.pytorch as spconv", "from anything4d.external import sparse_torch as spconv"))
        for name in ("full_attn", "serialized_attn", "windowed_attn"):
            edit(root, TDFY / f"modules/sparse/attention/{name}.py",
                 ("from .masked_sdpa import masked_sdpa",
                  "from anything4d.external.packed_attention import masked_sdpa"))

        edit(root, TDFY / "models/structured_latent_vae/decoder_gs.py",
             ('                sh_degree=0,', '                sh_degree=0,\n                device=x.feats.device,'))
        edit(root, TDFY / "representations/gaussian/gaussian_model.py",
             ('torch.tensor(self.scaling_bias)', 'torch.tensor(self.scaling_bias, device=self.aabb.device)'),
             ('torch.tensor(self.opacity_bias)', 'torch.tensor(self.opacity_bias, device=self.aabb.device)'),
             ('torch.zeros((4))', 'torch.zeros(4, device=self.aabb.device)'),
             (').cuda()', ')'))
        edit(root, TDFY / "representations/gaussian/general_utils.py",
             ('torch.zeros((L.shape[0], 6), dtype=torch.float, device="cuda")',
              'torch.zeros((L.shape[0], 6), dtype=torch.float, device=L.device)'),
             ('torch.zeros((q.size(0), 3, 3), device="cuda")',
              'torch.zeros((q.size(0), 3, 3), device=q.device)'),
             ('torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")',
              'torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device=s.device)'))

        shutil.copytree(root, DESTINATION, dirs_exist_ok=True)
    print(f"Prepared portable SAM 3D Objects at {DESTINATION.parent}")


if __name__ == "__main__":
    main()
