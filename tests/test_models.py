import dspy
from lib.config import (
    PIXTRAL_MODEL_NAME,
    MODAL_PIXTRAL_URL,
    MISTRAL_SMALL_MODEL_NAME,
    MODAL_MISTRAL_SMALL_URL,
)
from lib.helpers import encode_image
from PIL import Image

import os

api_key = os.getenv("API_KEY")


class Extract(dspy.Signature):
    image: dspy.Image = dspy.InputField(
        description="The document image containing a handwritten name of a school"
    )
    extracted: str = dspy.OutputField()


def test_pixtral(api_key, segmented_560263):
    lm = dspy.LM(
        model=f"openai/{PIXTRAL_MODEL_NAME}",
        model_type="chat",
        temperature=0.3,
        api_key=api_key.value,
        base_url=MODAL_PIXTRAL_URL,
    )

    dspy.settings.configure(lm=lm)

    extractor = dspy.ChainOfThought(Extract)

    Image.fromarray(segmented_560263["schule"]["array"]).save("temp.png")

    result = extractor(
        image=dspy.Image.from_PIL(
            Image.fromarray(segmented_560263["schule"]["array"])
        )
    )

    print(result.extracted)


def test_mistral_small(api_key, segmented_560263):
    lm = dspy.LM(
        model=f"openai/{MISTRAL_SMALL_MODEL_NAME}",
        model_type="chat",
        temperature=0.3,
        api_key=api_key.value,
        base_url=MODAL_MISTRAL_SMALL_URL,
    )

    dspy.settings.configure(lm=lm)

    extractor = dspy.ChainOfThought(Extract)

    result = extractor(
        image=dspy.Image.from_PIL(
            Image.fromarray(segmented_560263["schule"]["array"])
        )
    )

    print(result.extracted)
