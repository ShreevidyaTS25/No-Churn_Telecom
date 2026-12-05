import pickle, pandas as pd                                   
from flask import Flask, request, render_template_string     

app = Flask(__name__)                                         
b = pickle.load(open("churn_model.pkl", "rb"))                

CAT = ["telecom_partner", "gender", "state", "city"]          
NUM = ["age", "num_dependents", "estimated_salary", "calls_made", "sms_sent", "data_used"]

PAGE = """
<center>
<h2>Customer Churn Risk Predictor</h2>
</center>
<form method="POST">
  {% for c in CAT %}{{ c }}: <select name="{{ c }}">{% for v in b.categories[c] %}<option>{{ v }}</option>{% endfor %}</select><br><br>{% endfor %}
  {% for n in NUM %}{{ n }}: <input type="number" step="any" name="{{ n }}" required><br><br>{% endfor %}
  date_of_registration: <input type="date" name="date_of_registration" required><br><br>
  <button>Predict</button>
</form>
{% if msg %}<h3>{{ msg }}</h3>{% endif %}
"""

def churn_probability(f):
    row = pd.DataFrame([{**{c: f[c] for c in CAT}, **{n: float(f[n]) for n in NUM}}])
    reg = pd.to_datetime(f["date_of_registration"])
    row["tenure_days"] = (b["reference_date"] - reg).days
    row["registration_year"], row["registration_month"] = reg.year, reg.month
    row["registration_day"], row["registration_dayofweek"] = reg.day, reg.dayofweek
    for c in ["calls_made", "sms_sent", "data_used"]:
        row[c] = row[c].clip(lower=0)
    row["data_per_call"] = row["data_used"] / (row["calls_made"] + 1)
    row["sms_per_call"] = row["sms_sent"] / (row["calls_made"] + 1)
    row["salary_per_dependent"] = row["estimated_salary"] / (row["num_dependents"] + 1)
    row = pd.get_dummies(row).reindex(columns=b["feature_columns"], fill_value=0)
    return b["model"].predict_proba(b["scaler"].transform(row))[0][1]

@app.route("/", methods=["GET", "POST"])
def home():
    msg = None
    if request.method == "POST":
        try:
            p = churn_probability(request.form)
            msg = f"Churn probability: {p:.1%} - " + ("HIGH risk" if p >= b["cutoff"] else "Lower risk")
        except Exception as e:
            msg = "Please check the values entered: " + str(e)
    return render_template_string(PAGE, CAT=CAT, NUM=NUM, b=b, msg=msg)

if __name__ == "__main__":
    app.run(debug=True)