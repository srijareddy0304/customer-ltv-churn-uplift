"""SageMaker Pipeline definition - TEMPLATE (requires `pip install -r requirements-aws.txt`).

Steps: preprocess -> train (churn / LTV / uplift) -> evaluate -> score. Each step runs the same
code in clv_uplift/. Fill in ROLE, BUCKET and the entry-point scripts before running.
"""
import sagemaker
from sagemaker.processing import ScriptProcessor
from sagemaker.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep

ROLE = "arn:aws:iam::<ACCOUNT_ID>:role/<SAGEMAKER_ROLE>"
BUCKET = "s3://<YOUR_BUCKET>"
session = sagemaker.Session()

target_fraction = ParameterFloat("TargetFraction", default_value=0.30)
feature_path = ParameterString("FeaturePath", default_value=f"{BUCKET}/features/")

processor = ScriptProcessor(
    image_uri="<ECR_IMAGE_WITH_REQUIREMENTS>",
    command=["python3"],
    role=ROLE,
    instance_type="ml.m5.xlarge",
    instance_count=1,
    sagemaker_session=session,
)

run_pipeline = ProcessingStep(
    name="TrainEvaluateScore",
    processor=processor,
    code="clv_uplift/pipeline.py",  # package the repo into the image or source_dir
    job_arguments=["--config", "config/config.yaml"],
)

pipeline = Pipeline(
    name="clv-churn-uplift",
    parameters=[target_fraction, feature_path],
    steps=[run_pipeline],
    sagemaker_session=session,
)

if __name__ == "__main__":
    pipeline.upsert(role_arn=ROLE)
    pipeline.start()
