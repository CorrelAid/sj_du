from lib.celery.celery import app
from lib.dspy_factory import make_extractor
from PIL import Image
import dspy
import os
import numpy as np


@app.task(queue="queue_llm_api", acks_late=True)
def process_segment_task(segment_id, segment, model, base_url, api_key, segment_config):
    """
    Celery task to process a single segment asynchronously.
    """
    lm = dspy.LM(
        model=f"openai/{model}",
        model_type="chat",
        temperature=0.3,
        api_key=api_key,
        base_url=base_url,
        cache=False
    )

    with dspy.context(lm=lm):
        extractor = make_extractor(segment_id)
        segment = np.array(segment, dtype=np.uint8)
        image = dspy.Image.from_PIL(Image.fromarray(np.array(segment)))
        result = extractor(segment=image)

        conf = [s for s in segment_config if s["id"] == segment_id][0]
        extracted = {}

        if "subfields" in list(conf.keys()):
            for subfield in conf["subfields"]:
                extracted[subfield] = result[subfield]
        else:
            extracted[segment_id] = result[segment_id]

        tokens = sum(
            [
                x["usage"]["total_tokens"]
                for x in lm.history
                if x["usage"]["total_tokens"] is not None
            ]
        )

        return {"extracted": extracted, "tokens": tokens}
