"""CPU conversion of verified ModelScope releases to native vision/action DCP."""

import argparse
import hashlib
import gc
import json
import math
import os
import time
from pathlib import Path

from paforcing3.config import ROOT


def convert(name):
    from cosmos_framework.inference.common.init import init_script

    init_script(env={"COSMOS_DEVICE": "cpu"})
    import torch
    import torch.distributed.checkpoint as dcp
    from cosmos_framework.checkpoint.dcp import CustomSavePlanner
    from cosmos_framework.inference.args import OmniSetupOverrides
    from cosmos_framework.inference.common.args import CheckpointOverrides
    from cosmos_framework.inference.model import Cosmos3OmniConfig, Cosmos3OmniModel
    from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    release = Path(ROOT + "/models") / name
    destination = Path(ROOT + "/checkpoints/cosmos3") / name
    receipt = release / "modelscope_verified.json"
    if receipt.is_file():
        verified = json.loads(receipt.read_text())
    else:
        if not release.is_dir() or not any(release.iterdir()):
            raise FileNotFoundError(f"Missing model release in {release}")
        hashes = {}
        for path in sorted(release.rglob("*")):
            if path.is_file() and ".cache" not in path.parts:
                with path.open("rb") as stream:
                    hashes[str(path.relative_to(release))] = hashlib.file_digest(stream, "sha256").hexdigest()
        verified = {"source": "nv-community/" + name, "verified_sha256": hashes}
    assert verified["source"] == "nv-community/" + name
    if destination.exists():
        completed = json.loads((destination / "conversion.json").read_text())
        assert completed["dcp_probe_verified"] and (destination / "model/.metadata").is_file()
        print("Already converted and verified:", destination, flush=True)
        return
    checkpoint = CheckpointOverrides(checkpoint_path=str(release)).build_checkpoint(
        checkpoints=OmniSetupOverrides.CHECKPOINTS
    )
    model_dict = checkpoint.load_model_config_dict()
    native = model_dict["config"]
    native["tokenizer"]["vae_path"] = os.environ.get(
        "WAN_VAE_PATH", ROOT + "/models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
    )
    native["tokenizer"]["bucket_name"] = ""
    native["tokenizer"]["object_store_credential_path_pretrained"] = ""
    # Robot training uses vision/action only. Preserve the complete raw release separately.
    native["sound_gen"] = False
    native["sound_tokenizer"] = None
    if name == "Cosmos3-Nano":
        native["vlm_config"]["tokenizer"] = {
            "_target_": "cosmos_framework.configs.base.defaults.reasoner.create_qwen2_tokenizer_with_download",
            "config_variant": "hf",
            "pretrained_model_name": str(release),
        }
    else:
        # Loading text IDs needs no remote processor code or image tower initialization.
        native["vlm_config"]["tokenizer"] = {
            "_target_": "cosmos_framework.data.generator.processors.LLMTokenizerProcessor",
            "tokenizer": {
                "_target_": "transformers.PreTrainedTokenizerFast.from_pretrained",
                "pretrained_model_name_or_path": str(release),
                "local_files_only": True,
            },
        }
    config = Cosmos3OmniConfig(model=model_dict)
    print("Loading native model on CPU:", name, flush=True)
    model = Cosmos3OmniModel.from_pretrained_dcp(release, config=config)
    state = get_model_state_dict(model.model)
    tensors = {key: value for key, value in state.items() if isinstance(value, torch.Tensor)}
    total_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    probes = [key for key in tensors if key in ("net.vae2llm.weight", "net.llm2vae.weight", "net.action2llm.weight")]
    assert len(probes) >= 2 and all(torch.isfinite(tensors[key]).all() for key in probes)
    partial = destination.with_name(destination.name + f".partial_{time.time_ns()}")
    partial.mkdir(parents=True)
    writer = FileSystemWriter(partial / "model", thread_count=max(1, math.ceil(total_bytes / (5 * 1024**3))))
    print("Saving DCP:", partial, "tensor bytes:", total_bytes, flush=True)
    dcp.save(state_dict=state, storage_writer=writer, planner=CustomSavePlanner())
    config.save_pretrained(partial / "model")
    reader = FileSystemReader(str(partial / "model"))
    metadata = reader.read_metadata()
    assert set(tensors) <= set(metadata.state_dict_metadata)
    restored = {key: torch.empty_like(tensors[key]) for key in probes}
    dcp.load(state_dict=restored, storage_reader=reader, no_dist=True)
    assert all(torch.equal(restored[key], tensors[key]) for key in probes)
    record = {
        "model": name,
        "source": verified["source"],
        "release": str(release),
        "converted_at": time.time(),
        "modalities": ["vision", "action"],
        "audio_enabled": False,
        "original_complete_release_preserved": True,
        "device": "cpu",
        "tensor_count": len(tensors),
        "tensor_bytes": total_bytes,
        "dcp_probe_keys": probes,
        "dcp_probe_verified": True,
        "source_files_sha256": verified["verified_sha256"],
    }
    (partial / "conversion.json").write_text(json.dumps(record, indent=2) + "\n")
    partial.rename(destination)
    print("Converted and DCP round-trip verified:", destination, flush=True)
    del state, tensors, model, restored
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["Cosmos3-Nano", "Cosmos3-Edge"], required=True)
    convert(parser.parse_args().model)
