import json
import zipfile
import time
import os
from sarvamai import SarvamAI
from dotenv import load_dotenv

# Load .env file
load_dotenv()

client = SarvamAI(
    api_subscription_key=os.environ.get("SARVAM_API_KEY")
)

# Create a document intelligence job
job = client.document_intelligence.create_job(
    language="en-IN",
    output_format="html"
)
print(f"Job created: {job.job_id}")

# Upload image
job.upload_file("images/image.jpg")
print("Image uploaded")

# Start timing
start_time = time.perf_counter()
job.start()

# Wait for completion
status = job.wait_until_complete()
end_time = time.perf_counter()

inference_time = end_time - start_time
print(f"Job completed with state: {status.job_state}")
print(f"Inference time: {inference_time:.3f} seconds")

# Download output
job.download_output("./output.zip")
print("Output saved to ./output.zip")

# Extract ZIP
with zipfile.ZipFile("./output.zip", "r") as z:
    z.extractall("./output_folder")

# Read JSON and print caption
with open("./output_folder/metadata/page_001.json", "r") as f:
    data = json.load(f)

for block in data["blocks"]:
    if block["layout_tag"] == "image":
        caption = block["text"]
        print("Caption:", caption)