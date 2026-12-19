"""Run the VENDOR qwen_sparse_attn wheel over dumped cases (oracle).

Runs inside the isolated vendor venv (~/venv-qsa-vendor) where the vendor
prebuilt wheel is installed read-only. Loads the case dump produced by
tests/test_qsa_mars.py --dump-cases, calls the vendor API, and saves the
outputs for tests/compare_vendor.py.

Usage (vendor venv):
    python tests/run_vendor_oracle.py CASES_PT OUT_PT
"""

import sys

import torch

from qwen_sparse_attn import qsa_sparse_paged_attention


def main():
    cases_pt, out_pt = sys.argv[1], sys.argv[2]
    payload = torch.load(cases_pt, map_location="cpu", weights_only=False)
    results = {}
    for name, data in payload.items():
        case = {
            # NOTE: cpu->gpu .cuda() on 4-D tensors yields non-contiguous
            # strides on this torch build; force contiguity (the production
            # path allocates on-device and never hits this).
            k: (v.cuda().contiguous() if torch.is_tensor(v) else v)
            for k, v in data.items()
            if not k.startswith("_")
        }
        try:
            out = qsa_sparse_paged_attention(
                case["q"],
                case["k_cache"],
                case["v_cache"],
                case["logical_indices"],
                case["block_table"],
                case["token_to_req"],
                case["use_prefill_config"],
            )
            torch.cuda.synchronize()
            results[name] = out.cpu()
            print(f"[vendor OK ] {name}: {tuple(out.shape)} {out.dtype}")
        except Exception as exc:  # vendor rejects shape/config -> record it
            results[name] = None
            print(f"[vendor ERR] {name}: {type(exc).__name__}: {exc}")
    torch.save(results, out_pt)
    print(f"saved vendor outputs -> {out_pt}")


if __name__ == "__main__":
    main()