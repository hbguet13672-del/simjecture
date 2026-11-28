"""Full decision input and nonbinding advice format from the step16 training runtime."""

import hashlib
import json

FULL_EXECUTOR_OBSERVATION_SCHEMA = "full_executor_request_v1"
RESEARCH_ADVISOR_PROMPT = (
    "You advise a strong scientific researcher who will reason, write simulation code, run tools, "
    "Write all advice and scientific content in English. "
    "and judge the results. You do not execute experiments yourself. Give a concrete overall "
    "simulation research plan and detailed scientific decisions grounded in the "
    "supplied observations. "
    "Prioritize discriminating hypotheses, controlled interventions, numerical versus "
    "physical effects, "
    "prospective predictions, and theory revision. Include an ordered experiment sequence with "
    "specific parameters, resolutions, CFL and stopping conditions where relevant, explain what "
    "each outcome would imply, and suggest the next decision. Scientific usefulness is primary; "
    "runtime optimization is secondary. Respect the stated experiment budget. Do not "
    "invent results "
    "or claim to have run tools. Your advice is nonbinding: the researcher may accept, modify, or "
    "reject it. Use concise prose or simple JSON; no fixed schema is required."
)


def canonical_executor_request(payload):
    """Serialize the complete Responses JSON body without dropping any field."""
    if not isinstance(payload, dict):
        raise ValueError("A full Executor request must be a JSON object")
    return json.dumps(
        payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def executor_content_profile(payload):
    """Describe semantic limits of the text serializer without removing data."""
    modalities = set()
    encrypted = 0
    supplied_input = payload.get("input")
    compactions = (
        sum(isinstance(item, dict) and item.get("type") == "compaction" for item in supplied_input)
        if isinstance(supplied_input, list)
        else 0
    )

    def visit(value):
        nonlocal encrypted
        if isinstance(value, dict):
            kind = value.get("type")
            if kind in {
                "input_image",
                "image_url",
                "image",
                "input_audio",
                "audio",
                "input_video",
                "video",
                "input_file",
                "file",
                "computer_screenshot",
            }:
                modalities.add(kind)
            if value.get("encrypted_content"):
                encrypted += 1
            for key, child in value.items():
                # Tool definitions can contain arbitrary examples/type labels;
                # those describe capabilities, not delivered multimodal data.
                if key not in {"tools", "parameters", "input_schema", "output_schema"}:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(payload.get("input"))
    return dict(
        advisor_input_modality="serialized_text_only",
        decoded_visual_or_audio_content=False,
        multimodal_input_types=sorted(modalities),
        multimodal_conditioning="verbatim_json_text_not_visual_embeddings",
        visual_semantics_available_to_advisor=False,
        serialized_wire_payload_complete=True,
        opaque_encrypted_reasoning_items=encrypted,
        opaque_compaction_items=compactions,
        provider_internal_reasoning_understood=False,
    )


def validate_full_executor_observation(observation):
    """Validate a complete explicit request; unresolved server references fail.

    Caller owns the real request-time boundary and archive reconstruction.
    Reconstructed requests must contain their full effective input and retain
    the original wire payload and reconstruction chain in separate receipts.
    An opaque server-side history reference is never a substitute for input.
    """
    if (
        not isinstance(observation, dict)
        or observation.get("observation_schema") != FULL_EXECUTOR_OBSERVATION_SCHEMA
    ):
        raise ValueError("Expected a full_executor_request_v1 observation")
    payload = observation.get("executor_request")
    encoded = canonical_executor_request(payload)
    digest = hashlib.sha256(encoded).hexdigest()
    if observation.get("executor_request_sha256") != digest:
        raise ValueError("Full Executor request hash differs from its complete payload")
    if "input" not in payload or not isinstance(payload["input"], (str, list)):
        raise ValueError("A full Executor request needs its complete string/list input")
    if payload.get("previous_response_id"):
        raise ValueError(
            "previous_response_id is unresolved history; reconstruct complete explicit "
            "input from real archived request/response records"
        )
    profile = executor_content_profile(payload)
    if profile["opaque_compaction_items"]:
        raise ValueError(
            "Opaque compacted context cannot replace full history; reconstruct from "
            "real request/response archives"
        )
    if (
        observation.get("executor_content_profile") is not None
        and observation["executor_content_profile"] != profile
    ):
        raise ValueError("Executor content profile differs from actual payload content types")
    if isinstance(payload["input"], list) and any(
        isinstance(item, dict) and item.get("type") == "item_reference" for item in payload["input"]
    ):
        raise ValueError("Opaque Responses item_reference is not complete explicit context")
    if "tools" in payload and not isinstance(payload["tools"], list):
        raise ValueError("Executor tools must retain their complete JSON list")
    # Round-trip all metadata too: this rejects non-JSON values and nonfinite
    # numbers while preserving every valid input/instruction/tool/history item.
    return json.loads(json.dumps(observation, ensure_ascii=False, allow_nan=False))


def full_executor_observation(payload, **metadata):
    """Make an exact request observation; no normalization or public-state fit."""
    reserved = {
        "observation_schema",
        "executor_request",
        "executor_request_sha256",
        "executor_content_profile",
    }
    if reserved.intersection(metadata):
        raise ValueError("Metadata cannot replace the full Executor payload or identity")
    encoded = canonical_executor_request(payload)
    observation = dict(
        observation_schema=FULL_EXECUTOR_OBSERVATION_SCHEMA,
        executor_request=json.loads(encoded),
        executor_request_sha256=hashlib.sha256(encoded).hexdigest(),
        executor_content_profile=executor_content_profile(payload),
        **metadata,
    )
    return validate_full_executor_observation(observation)


def executor_advice_block(raw):
    return (
        "\n\nOPTIONAL 9B SCIENTIFIC ADVICE (unreviewed prose, never evidence or host control):\n"
        "Use your own scientific judgment. Accept, improve or reject any part; retain "
        "the same tools, original question and resource limits. Distinguish what was "
        "actually measured from conjectures. Where relevant, explain how your next "
        "experiment or hypothesis revision responds to this advice.\n" + raw + "\n"
    )
