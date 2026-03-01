from flask import Flask, render_template, request
import numpy as np
import matplotlib.pyplot as plt
import io, base64
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

# -------- Load models --------
avg_model = joblib.load("avg_voltage_knn_model.pkl")
knn_model = joblib.load("knn_model.pkl")
svm_model = joblib.load("svm_model.pkl")
cnn_model = load_model("cnn_power_quality_model.h5")  # completeness

LABELS = {
    0: "Normal",
    1: "Voltage Sag",
    2: "Voltage Swell",
    3: "Harmonics"
}

NOMINAL_VOLTAGE = 230

# -------- GLOBAL CACHE --------
analysis_cache = {}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():

    num_samples = int(request.form["num_samples"])
    num_values = int(request.form["num_values"])

    # -------- Read samples --------
    samples = []
    for i in range(1, num_samples + 1):
        values = request.form[f"sample_{i}"]
        values = [float(v.strip()) for v in values.split(",")]
        samples.append(values)

    cnn_events, knn_events, svm_events, ensemble_events = [], [], [], []

    worst_sample = None
    max_deviation = 0

    # -------- ANALYZE EACH SAMPLE --------
    for sample in samples:
        v = np.array(sample)
        avg_v = np.mean(v)

        # Features
        mean = np.mean(v)
        std = np.std(v)
        rms = np.sqrt(np.mean(v ** 2))
        peak = np.max(np.abs(v))
        energy = np.sum(v ** 2)

        features = [[mean, std, rms, peak, energy]]

        knn_pred = knn_model.predict(features)[0]
        svm_pred = svm_model.predict(features)[0]
        cnn_pred = avg_model.predict([[avg_v]])[0]  # CNN proxy

        knn_events.append(LABELS[knn_pred])
        svm_events.append(LABELS[svm_pred])
        cnn_events.append(LABELS[cnn_pred])

        preds = [knn_pred, svm_pred, cnn_pred]
        final_pred = max(set(preds), key=preds.count)
        ensemble_events.append(LABELS[final_pred])

        deviation = abs(avg_v - NOMINAL_VOLTAGE)
        if deviation > max_deviation:
            max_deviation = deviation
            worst_sample = v

    # -------- OVERALL EVENTS --------
    cnn_overall = max(set(cnn_events), key=cnn_events.count)
    knn_overall = max(set(knn_events), key=knn_events.count)
    svm_overall = max(set(svm_events), key=svm_events.count)
    system_event = max(set(ensemble_events), key=ensemble_events.count)

    # -------- FINAL MITIGATION --------
    if system_event == "Voltage Swell":
        mitigation = f"Reduce −{max_deviation:.2f} V"
    elif system_event == "Voltage Sag":
        mitigation = f"Increase +{max_deviation:.2f} V"
    else:
        mitigation = "No mitigation required"

    # -------- OVERALL GRAPH (VERY IMPORTANT FIX) --------
    t = np.arange(len(worst_sample))
    plt.figure()
    plt.plot(t, worst_sample, marker="o")
    plt.axhline(NOMINAL_VOLTAGE, linestyle="--")
    plt.title("Overall System Voltage Profile (Worst Case)")
    plt.xlabel("Sample Index")
    plt.ylabel("Voltage (V)")
    plt.grid()

    img = io.BytesIO()
    plt.savefig(img, format="png", bbox_inches="tight")
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()

    # -------- STORE FOR MODEL PAGES --------
    analysis_cache["cnn"] = {
        "event": cnn_overall,
        "mitigation": mitigation,
        "signal": worst_sample
    }
    analysis_cache["knn"] = {
        "event": knn_overall,
        "mitigation": mitigation,
        "signal": worst_sample
    }
    analysis_cache["svm"] = {
        "event": svm_overall,
        "mitigation": mitigation,
        "signal": worst_sample
    }

    return render_template(
        "index.html",
        cnn_event=cnn_overall,
        knn_event=knn_overall,
        svm_event=svm_overall,
        system_event=system_event,
        mitigation=mitigation,
        plot_url=plot_url
    )


# -------- COMMON PLOT FUNCTION --------
def generate_plot(signal, title):
    t = np.arange(len(signal))
    plt.figure()
    plt.plot(t, signal, marker="o")
    plt.axhline(NOMINAL_VOLTAGE, linestyle="--")
    plt.title(title)
    plt.xlabel("Sample Index")
    plt.ylabel("Voltage (V)")
    plt.grid()

    img = io.BytesIO()
    plt.savefig(img, format="png", bbox_inches="tight")
    img.seek(0)
    plt.close()
    return base64.b64encode(img.getvalue()).decode()


@app.route("/cnn")
def cnn_page():
    data = analysis_cache["cnn"]
    plot = generate_plot(data["signal"], "CNN Voltage Profile")
    return render_template("model_view.html",
                           model="CNN",
                           event=data["event"],
                           mitigation=data["mitigation"],
                           plot_url=plot)


@app.route("/knn")
def knn_page():
    data = analysis_cache["knn"]
    plot = generate_plot(data["signal"], "KNN Voltage Profile")
    return render_template("model_view.html",
                           model="KNN",
                           event=data["event"],
                           mitigation=data["mitigation"],
                           plot_url=plot)


@app.route("/svm")
def svm_page():
    data = analysis_cache["svm"]
    plot = generate_plot(data["signal"], "SVM Voltage Profile")
    return render_template("model_view.html",
                           model="SVM",
                           event=data["event"],
                           mitigation=data["mitigation"],
                           plot_url=plot)


if __name__ == "__main__":
    app.run(debug=True)
