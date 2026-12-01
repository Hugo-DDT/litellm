from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import OpenAIImageGenerationOptionalParams
from litellm.types.utils import ImageObject, ImageResponse, ImageUsage, ImageUsageInputTokensDetails

_DEFAULT_API_BASE: Final = "https://openrouter.ai/api/v1"
_DEFAULT_CHAT_URL: Final = "https://openrouter.ai/api/v1/chat/completions"
_DEFAULT_IMAGES_URL: Final = "https://openrouter.ai/api/v1/images"
_CHAT_SUFFIX: Final = "/chat/completions"
_IMAGES_API_FLAG: Final = "supports_openrouter_images_api"
_CHAT_REJECTION: Final = "cannot be used with the chat/completions endpoint"
_IMAGES_HINT: Final = "/api/v1/images"
_MODALITY_REJECTION: Final = "No endpoints found that support the requested output modalities"
_IMAGE_ONLY_MODELS: Final = frozenset({"openai/gpt-image-2.6-sunburst"})
_CHAT_GENERATION_PARAMS: Final[tuple[OpenAIImageGenerationOptionalParams, ...]] = ("size", "quality", "n")
_IMAGES_GENERATION_PARAMS: Final[tuple[OpenAIImageGenerationOptionalParams, ...]] = (
    "n",
    "size",
    "quality",
    "response_format",
    "aspect_ratio",
    "output_format",
)
_IMAGES_API_PARAMS: Final = frozenset(_IMAGES_GENERATION_PARAMS)
_BODY_SKIP: Final = frozenset({"model", "prompt", "messages", "modalities", "image_config", "input_references"})
_QUALITY_ALIASES: Final = MappingProxyType({"hd": "high", "standard": "auto"})


class _TokenDetails(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    image_tokens: int = 0


class _ImagesApiUsage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float | None = None
    cost_details: Mapping[str, object] | None = None
    completion_tokens_details: _TokenDetails | None = None
    prompt_tokens_details: _TokenDetails | None = None


class _ImagesApiImage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    url: str | None = None
    b64_json: str | None = None
    revised_prompt: str | None = None


class _ImagesApiResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    data: tuple[_ImagesApiImage, ...] = ()
    usage: _ImagesApiUsage | None = None
    model: str | None = None


def openrouter_model_id(model: str) -> str:
    prefix: Final = "openrouter/"
    remainder: Final = model[len(prefix) :]
    if model.startswith(prefix) and "/" in remainder:
        return remainder
    return model


def _known_image_only(model_id: str) -> bool:
    base, separator, _variant = model_id.partition(":")
    return model_id in _IMAGE_ONLY_MODELS or (separator == ":" and base in _IMAGE_ONLY_MODELS)


def _flag_value(row: Mapping[str, object] | None) -> bool | None:
    if row is None:
        return None
    value: Final = row.get(_IMAGES_API_FLAG)
    return value if isinstance(value, bool) else None


def _as_object(value: object) -> object:
    return value


def _catalog_row(key: str) -> Mapping[str, object] | None:
    raw: Final = _as_object(
        litellm.model_cost.get(key)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType] # model_cost is an untyped global catalog
    )
    return as_str_mapping(raw)


def _images_api_flag(model_id: str) -> bool | None:
    flags: Final = (
        _flag_value(_catalog_row(f"openrouter/{model_id}")),
        _flag_value(_catalog_row(model_id)),
    )
    present: Final = tuple(flag for flag in flags if flag is not None)
    return present[0] if present else None


def uses_openrouter_images_api(model: str) -> bool:
    model_id: Final = openrouter_model_id(model)
    flag: Final = _images_api_flag(model_id)
    if flag is not None:
        return flag
    return _known_image_only(model_id)


def supported_image_generation_params(model: str) -> tuple[OpenAIImageGenerationOptionalParams, ...]:
    if uses_openrouter_images_api(model):
        return _IMAGES_GENERATION_PARAMS
    return _CHAT_GENERATION_PARAMS


def openrouter_images_url(api_base: str | None) -> str:
    if not api_base:
        return _DEFAULT_IMAGES_URL
    base: Final = api_base.rstrip("/").removesuffix(_CHAT_SUFFIX)
    return ensure_api_route(base, "images")


def openrouter_generation_url(api_base: str | None, model: str) -> str:
    if uses_openrouter_images_api(model):
        return openrouter_images_url(api_base)
    if api_base:
        return ensure_api_route(api_base, "chat/completions")
    return _DEFAULT_CHAT_URL


def openrouter_edit_url(api_base: str | None, model: str) -> str:
    configured: Final = api_base or get_secret_str("OPENROUTER_API_BASE") or _DEFAULT_API_BASE
    if uses_openrouter_images_api(model):
        return openrouter_images_url(configured)
    return ensure_api_route(configured, "chat/completions")


def is_openrouter_image_only_rejection(error: BaseException) -> bool:
    if not isinstance(error, httpx.HTTPStatusError) or error.response.status_code != 404:
        return False
    text: Final = error.response.text
    if _CHAT_REJECTION in text and _IMAGES_HINT in text:
        return True
    return _MODALITY_REJECTION in text and "image" in text


def _generation_param(key: str, value: object) -> object:
    if key != "quality" or not isinstance(value, str):
        return value
    return _QUALITY_ALIASES.get(value, value)


def images_api_generation_params(non_default_params: Mapping[str, object], drop_params: bool) -> Mapping[str, object]:
    return {
        key: _generation_param(key, value)
        for key, value in non_default_params.items()
        if key in _IMAGES_API_PARAMS or not drop_params
    }


def _provider_fields(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    config: Final = as_str_mapping(optional_params.get("image_config")) or MappingProxyType({})
    forwarded: Final = {
        key: _generation_param(key, value) for key, value in optional_params.items() if key not in _BODY_SKIP
    }
    aspect_ratio: Final = forwarded.get("aspect_ratio", config.get("aspect_ratio"))
    resolution: Final = forwarded.get("resolution", config.get("image_size"))
    additions: Final = {
        key: value
        for key, value in (("aspect_ratio", aspect_ratio), ("resolution", resolution))
        if key not in forwarded and value is not None
    }
    return {**forwarded, **additions}


def images_api_generation_body(model: str, prompt: str, optional_params: Mapping[str, object]) -> Mapping[str, object]:
    return {"model": model, "prompt": prompt, **_provider_fields(optional_params)}


def images_api_edit_body(
    model: str,
    prompt: str | None,
    input_references: Sequence[Mapping[str, object]],
    optional_params: Mapping[str, object],
) -> Mapping[str, object]:
    prompt_field: Final = {"prompt": prompt} if isinstance(prompt, str) and prompt else {}
    references: Final = {"input_references": list(input_references)} if input_references else {}
    return {"model": model, **prompt_field, **references, **_provider_fields(optional_params)}


def is_images_api_payload(payload: object) -> bool:
    body: Final = as_str_mapping(payload)
    return body is not None and "choices" not in body and isinstance(body.get("data"), list)


def _image_object(image: _ImagesApiImage) -> ImageObject:
    if image.b64_json:
        url: Final = None if image.url is None or image.url.startswith("data:") else image.url
        return ImageObject(b64_json=image.b64_json, url=url, revised_prompt=image.revised_prompt)
    if image.url is not None and image.url.startswith("data:"):
        _prefix, separator, encoded = image.url.partition(",")
        return ImageObject(b64_json=encoded if separator else None, url=None, revised_prompt=image.revised_prompt)
    return ImageObject(b64_json=None, url=image.url, revised_prompt=image.revised_prompt)


def _usage(parsed: _ImagesApiUsage) -> ImageUsage:
    input_image_tokens: Final = (
        parsed.prompt_tokens_details.image_tokens if parsed.prompt_tokens_details is not None else 0
    )
    output_tokens: Final = (
        parsed.completion_tokens_details.image_tokens
        if parsed.completion_tokens_details is not None and parsed.completion_tokens_details.image_tokens
        else parsed.completion_tokens
    )
    return ImageUsage(
        input_tokens=parsed.prompt_tokens,
        input_tokens_details=ImageUsageInputTokensDetails(
            image_tokens=input_image_tokens,
            text_tokens=parsed.prompt_tokens - input_image_tokens,
        ),
        output_tokens=output_tokens,
        total_tokens=parsed.total_tokens,
    )


def _hidden(model_response: ImageResponse, parsed: _ImagesApiResponse, model: str) -> Mapping[str, object]:
    base: Final[Mapping[str, object]] = {"model": parsed.model or model, **model_response.hidden_params}
    usage: Final = parsed.usage
    if usage is None:
        return base
    cost_headers: Final = (
        {
            "additional_headers": {
                **(as_str_mapping(base.get("additional_headers")) or {}),
                "llm_provider-x-litellm-response-cost": usage.cost,
            }
        }
        if usage.cost is not None
        else {}
    )
    details: Final = (
        {
            "response_cost_details": {
                **(as_str_mapping(base.get("response_cost_details")) or {}),
                **dict(usage.cost_details),
            }
        }
        if usage.cost_details
        else {}
    )
    return {**base, **cost_headers, **details}


def apply_images_api_response(model: str, payload: object, model_response: ImageResponse) -> ImageResponse:
    parsed: Final = _ImagesApiResponse.model_validate(payload)
    model_response.data = [  # rebind-ok: the transform fills the ImageResponse the caller passed in
        _image_object(image) for image in parsed.data if image.url or image.b64_json
    ]
    if parsed.usage is not None:
        model_response.usage = _usage(
            parsed.usage
        )  # rebind-ok: the transform fills the ImageResponse the caller passed in
    model_response.hidden_params = dict(  # rebind-ok: the transform fills the ImageResponse the caller passed in
        _hidden(model_response, parsed, model)
    )
    return model_response
