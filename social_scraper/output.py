from .utils import save_json


def save_outputs(output_dir, profile_hash_value, evidence, audit):
    evidence_path = output_dir / f"{profile_hash_value}.json"
    audit_path = output_dir / f"{profile_hash_value}_complete.json"
    save_json(evidence, evidence_path)
    save_json(audit, audit_path)
    return evidence_path, audit_path
