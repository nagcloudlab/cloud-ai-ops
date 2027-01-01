# Lab 4: our own image = the official model server + our model, ready to run anywhere
FROM openvino/model_server:2026.4.1

# the model versions travel inside the image (1 = v1, 2 = v2)
COPY model_repository /models

# the settings we typed on the command line, now baked in
CMD ["--model_name", "fraud", "--model_path", "/models/fraud", "--rest_port", "8080", \
     "--model_version_policy", "{\"all\": {}}", "--metrics_enable"]
