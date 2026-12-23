"""Demo page for one X-ray at a time. Run on your own computer: python app.py --model best.pt"""
import argparse
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).parent / "src"))
from boneage.predict import NOTICE, BoneAgePredictor, describe


def build_page(predictor: BoneAgePredictor) -> gr.Interface:
    def estimate(image_path, sex):
        if not image_path or not sex:
            raise gr.Error("Choose an X-ray and select boy or girl.")
        try:
            return describe(predictor.predict(image_path, sex))
        except (ValueError, IOError) as error:
            raise gr.Error(str(error))

    return gr.Interface(
        fn=estimate,
        inputs=[gr.Image(type="filepath", image_mode=None, label="Left-hand X-ray"), gr.Radio(["boy", "girl"], label="Sex")],
        outputs=gr.Textbox(label="Estimated bone age"),
        title="Bone age demo",
        description=f"{NOTICE} The page gives a number for any image, so first check that it is a hand X-ray.",
        flagging_mode="never",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("--model", type=Path, required=True)
    build_page(BoneAgePredictor(parser.parse_args().model)).launch()
