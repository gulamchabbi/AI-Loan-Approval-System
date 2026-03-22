from flask import Flask, request, render_template_string
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# -------------------------------
# 🔹 TRAIN MODEL (inside same file)
# -------------------------------

data = {
    'Income': [50000, 30000, 40000, 60000, 20000, 70000],
    'Loan_Amount': [20000, 10000, 15000, 25000, 8000, 30000],
    'Credit_Score': [700, 600, 650, 720, 580, 750],
    'Employment': ['Yes', 'No', 'Yes', 'Yes', 'No', 'Yes'],
    'Loan_Status': ['Approved', 'Rejected', 'Approved', 'Approved', 'Rejected', 'Approved']
}

df = pd.DataFrame(data)

le = LabelEncoder()
df['Employment'] = le.fit_transform(df['Employment'])
df['Loan_Status'] = le.fit_transform(df['Loan_Status'])

X = df[['Income', 'Loan_Amount', 'Credit_Score', 'Employment']]
y = df['Loan_Status']

model = DecisionTreeClassifier()
model.fit(X, y)

# -------------------------------
# 🔹 HTML UI (inside Python)
# -------------------------------

html = """
<!DOCTYPE html>
<html>
<head>
    <title>Loan Approval AI</title>
    <style>
        body {
            background: url('https://images.unsplash.com/photo-1560518883-ce09059eeffa');
            background-size: cover;
            font-family: Arial;
            color: white;
            text-align: center;
        }
        .box {
            margin-top: 100px;
            background: rgba(0,0,0,0.6);
            padding: 30px;
            display: inline-block;
            border-radius: 10px;
        }
        input {
            padding: 10px;
            margin: 10px;
            width: 200px;
        }
        button {
            padding: 10px 20px;
            background: green;
            color: white;
            border: none;
        }
    </style>
</head>
<body>
    <div class="box">
        <h2>💰 Loan Approval Prediction</h2>
        <form method="POST">
            <input type="number" name="income" placeholder="Income" required><br>
            <input type="number" name="loan" placeholder="Loan Amount" required><br>
            <input type="number" name="credit" placeholder="Credit Score" required><br>
            <input type="number" name="employment" placeholder="Employment (1=Yes, 0=No)" required><br>
            <button type="submit">Predict</button>
        </form>
        <h3>{{result}}</h3>
    </div>
</body>
</html>
"""

# -------------------------------
# 🔹 ROUTE
# -------------------------------

@app.route('/', methods=['GET', 'POST'])
def home():
    result = ""

    if request.method == 'POST':
        income = int(request.form['income'])
        loan = int(request.form['loan'])
        credit = int(request.form['credit'])
        employment = int(request.form['employment'])

        prediction = model.predict([[income, loan, credit, employment]])

        if prediction[0] == 1:
            result = "✅ Loan Approved"
        else:
            result = "❌ Loan Rejected"

    return render_template_string(html, result=result)

# -------------------------------
# 🔹 RUN APP
# -------------------------------

if __name__ == '__main__':
    app.run(debug=True)