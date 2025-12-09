from lib.config import MISTRAL_SMALL_MODEL_NAME, MODAL_MISTRAL_SMALL_URL
from lib.improc import encode_image
from openai import OpenAI
import pytesseract

def test_mistral_small_deployment(api_key):
    client = OpenAI(api_key=api_key.value, base_url=MODAL_MISTRAL_SMALL_URL)

    image_path = "tests/test.png"

    base64_image = encode_image(image_path)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What’s in this image? Describe the colors and geometric shapes."},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                },
            ],
        }
    ]

    print(f"Sending a sample message to {MODAL_MISTRAL_SMALL_URL}")

    response = client.chat.completions.create(
        model=MISTRAL_SMALL_MODEL_NAME, messages=messages, temperature=0.7
    )

    output = response.choices[0].message.content
    assert isinstance(output, str)
    assert "color" in output

    print(output)


def test_digit_deployment(api_key,segmented_560263):
    ref = segmented_560263["reference_number"]["array"]
    custom_config = r'--oem 3 --psm 7 outputbase digits'  # Only recognize digits
    digits = pytesseract.image_to_string(ref, config=custom_config)
    assert int(digits) == 560263