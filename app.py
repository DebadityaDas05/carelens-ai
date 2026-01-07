from flask import Flask, render_template, request
from predict import predict_image
import os

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    if request.method == "POST":
        file = request.files["image"]
        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)
        result = predict_image(path)

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
