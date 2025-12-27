import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import os

# ---------- DATA PATHS ----------
DATA_PATHS = {
    'Animals': r"C:\Users\hp\Desktop\SEM 5\NLP\Lect\ASS\ass 2\merge\merge\AnimalInformation.csv",
    'Loan': r"C:\Users\hp\Desktop\SEM 5\NLP\Lect\ASS\ass 2\merge\merge\weatherAndRoadCondition.csv",
    'Weather': r"C:\Users\hp\Desktop\SEM 5\NLP\Lect\ASS\ass 2\merge\merge\weatherAndRoadCondition.csv",
    'Email': r"C:\Users\hp\Desktop\SEM 5\NLP\Lect\ASS\ass 2\merge\merge\EmailSpamDetectionUpdated.csv",
}

# ---------- FALLBACK SAMPLE DATA ----------
SAMPLE_DATA = {}
SAMPLE_DATA['Animal'] = pd.DataFrame([
    [0,'Dog','Medium','Black','Yes'],
    [1,'Dog','Big','White','No'],
    [2,'Rat','Small','White','Yes'],
    [3,'Cow','Big','White','Yes'],
    [4,'Cow','Small','Brown','No'],
    [5,'Cow','Big','Black','Yes'],
    [6,'Rat','Big','Brown','No'],
    [7,'Dog','Small','Brown','Yes'],
    [8,'Dog','Medium','Brown','Yes'],
    [9,'Cow','Medium','White','No'],
    [10,'Dog','Small','Black','Yes'],
    [11,'Rat','Medium','Black','No'],
    [12,'Rat','Small','Brown','No'],
    [13,'Cow','Big','White','Yes'],
], columns=['Index','Animal','Size','Color','Pettable'])

SAMPLE_DATA['Loan'] = pd.DataFrame([
    [1,'Young','High','Good','Employed','Yes'],
    [2,'Middle','Low','Poor','Unemployed','No'],
    [3,'Senior','High','Excellent','Retired','Yes'],
    [4,'Young','Low','Good','Employed','No'],
    [5,'Middle','High','Poor','Employed','Yes'],
    [6,'Senior','Low','Excellent','Retired','No'],
], columns=['ID','AgeGroup','IncomeLevel','CreditScore','EmploymentStatus','LoanApproved'])

SAMPLE_DATA['Weather'] = pd.DataFrame([
    [0,'Rain','Good','Light','No','Yes'],
    [1,'Snow','Bad','Normal','Yes','Yes'],
    [2,'Clear','Average','High','No','Yes'],
    [3,'Rain','Average','Light','No','No'],
], columns=['Index','Weather','Road','Traffic','Engine','Accident'])

SAMPLE_DATA['Email'] = pd.DataFrame([
    [101,'Yes','Yes','Yes','No','Yes'],
    [102,'No','No','Yes','Yes','No'],
    [103,'Yes','Yes','No','No','Yes'],
], columns=['ID','Offer','Link','Greeting','Known','Spam'])

# ---------- CONFIG ----------
DATA_CONFIG = {
    'Animal': ('Pettable', ['Animal','Size','Color']),
    'Loan': ('LoanApproved', ['AgeGroup','IncomeLevel','CreditScore','EmploymentStatus']),
    'Weather': ('Accident', ['Weather','Road','Traffic','Engine']),
    'Email': ('Spam', ['Offer','Link','Greeting','Known']),
}

# ---------- UTILITY ----------
def load_dataset(name):
    path = DATA_PATHS.get(name)
    if path and os.path.exists(path):
        try:
            df = pd.read_csv(path)
            df.columns = [c.strip().replace('\n','') for c in df.columns]
            return df
        except Exception as e:
            print(f"Failed to load {name}: {e}")
    return SAMPLE_DATA[name].copy()

def _norm_str(s):
    return str(s).strip().lower()

# ---------- NAIVE BAYES CORE ----------
def categorical_naive_bayes_exact(df, feature_columns, label_column, feature_values):
    df = df.copy()
    df['_label_norm'] = df[label_column].astype(str).map(_norm_str)
    classes = df['_label_norm'].unique().tolist()
    for col in feature_columns:
        df['f' + col] = df[col].astype(str).map(_norm_str)
    norm_values = [_norm_str(v) for v in feature_values]

    total = len(df)
    priors = {cls: len(df[df['_label_norm'] == cls]) / total for cls in classes}
    class_display = {cls: df[df['_label_norm'] == cls][label_column].astype(str).iloc[0].strip() for cls in classes}

    steps, class_scores = [], {}
    for cls in classes:
        steps.append(f"--- Class: {class_display[cls]} ---")
        prior = priors[cls]
        score = prior
        subset = df[df['_label_norm'] == cls]
        subset_count = len(subset)

        for i, col in enumerate(feature_columns):
            norm_col = 'f' + col
            val = norm_values[i]
            k = len(df[norm_col].unique())
            count = len(subset[subset[norm_col] == val])
            cond_prob = (count + 1) / (subset_count + k)
            steps.append(f"P({col}={feature_values[i]} | class={class_display[cls]}) = ({count}+1)/({subset_count}+{k}) = {cond_prob:.6f}")
            score *= cond_prob

        class_scores[cls] = score
        steps.append(f"Unnormalized posterior = {score:.10f}\n")

    total_score = sum(class_scores.values())
    normalized = {class_display[c]: (class_scores[c]/total_score if total_score>0 else 0) for c in classes}
    prediction = class_display[max(class_scores, key=class_scores.get)] if total_score>0 else list(class_display.values())[0]

    return {
        'priors': {class_display[c]: priors[c] for c in classes},
        'unnormalized': {class_display[c]: class_scores[c] for c in classes},
        'normalized': normalized,
        'steps': steps,
        'prediction': prediction
    }

# ---------- GUI ----------
class NaiveBayesApp(tk.Tk):
    def __init__(self):  # FIXED: Changed _init_ to __init__
        super().__init__()
        self.title('Naive Bayes Classifier - Smart GUI')
        self.geometry('1000x650')
        self.configure(bg='#121212')

        self.datasets = list(DATA_CONFIG.keys())
        self.loaded = {n: load_dataset(n) for n in self.datasets}
        self.selected_dataset = tk.StringVar(value='Select Model')

        self.style = ttk.Style(self)
        self._set_dark_theme()
        self._build_ui()

    def _set_dark_theme(self):
        self.style.theme_use('clam')
        self.style.configure('.', background='#121212', foreground='white', fieldbackground='#1E1E1E')
        self.style.configure('TLabel', background='#121212', foreground='white')
        self.style.configure('TFrame', background='#121212')
        self.style.configure('TButton', background='#2B2B2B', foreground='white', padding=6)
        self.style.map('TButton', background=[('active', '#00897B')])
        self.style.configure('TCombobox', fieldbackground='#1E1E1E', background='#1E1E1E', foreground='white')
        self.option_add('*TCombobox*Listbox.background', '#1E1E1E')
        self.option_add('*TCombobox*Listbox.foreground', 'white')

    def _build_ui(self):
        title = ttk.Label(self, text='🧠 Naive Bayes Classifier', font=('Segoe UI', 18, 'bold'))
        title.pack(pady=10)

        model_frame = ttk.Frame(self)
        model_frame.pack(pady=15)
        ttk.Label(model_frame, text='Select Model:', font=('Segoe UI', 12)).pack(side='left', padx=5)

        model_dropdown = ttk.Combobox(model_frame, values=self.datasets, textvariable=self.selected_dataset, state='readonly', width=25)
        model_dropdown.pack(side='left', padx=5)
        ttk.Button(model_frame, text='Load', command=self.on_model_select).pack(side='left', padx=8)

        self.form_frame = ttk.LabelFrame(self, text='Input Features', padding=10)
        self.form_frame.pack(fill='x', padx=30, pady=15)

        self.predict_btn = ttk.Button(self, text='🔮 Predict', command=self.on_predict)
        self.predict_btn.pack(pady=10)

        self.output_label = ttk.Label(self, text='Prediction: -', font=('Segoe UI', 13, 'bold'))
        self.output_label.pack(anchor='w', padx=40, pady=(10, 5))

        self.output_box = tk.Text(self, width=110, height=20, bg='#1E1E1E', fg='white', insertbackground='white', wrap='word')
        self.output_box.pack(padx=30, pady=10)

    def on_model_select(self):
        name = self.selected_dataset.get()
        if name == 'Select Model':
            messagebox.showwarning("Select Model", "Please choose a valid model.")
            return

        df = self.loaded[name]
        label_col, feature_cols = DATA_CONFIG[name]

        for w in self.form_frame.winfo_children():
            w.destroy()

        self.dropdown_vars = []
        for col in feature_cols:
            vals = sorted(df[col].astype(str).map(lambda x: x.strip()).unique().tolist())
            var = tk.StringVar(value=vals[0] if vals else '')
            self.dropdown_vars.append((col, var))

            row = ttk.Frame(self.form_frame)
            row.pack(anchor='w', pady=5)
            ttk.Label(row, text=f"{col}:", width=20).pack(side='left')
            ttk.Combobox(row, values=vals, textvariable=var, state='readonly', width=25).pack(side='left', padx=5)

        self.output_label.config(text=f"Dataset: {name} | Target: {label_col}")
        self.output_box.delete('1.0', 'end')
        self.output_box.insert('end', f"{name} model loaded successfully.\n")

    def on_predict(self):
        name = self.selected_dataset.get()
        if name == 'Select Model':
            messagebox.showwarning('No Model', 'Please select a model first.')
            return

        df = self.loaded[name]
        label_col, feature_cols = DATA_CONFIG[name]
        values = [v.get() for _, v in self.dropdown_vars]

        if any(v == '' for v in values):
            messagebox.showwarning('Missing Input', 'Please fill all input values.')
            return

        res = categorical_naive_bayes_exact(df, feature_cols, label_col, values)
        self.output_label.config(text=f"Prediction: {res['prediction']}")

        self.output_box.delete('1.0', 'end')
        self.output_box.insert('end', '=== Priors ===\n')
        for k,v in res['priors'].items():
            self.output_box.insert('end', f"P({k}) = {v:.6f}\n")

        self.output_box.insert('end', '\n=== Steps ===\n')
        for line in res['steps']:
            self.output_box.insert('end', line + '\n')

        self.output_box.insert('end', '\n=== Posterior Probabilities ===\n')
        for k,v in res['normalized'].items():
            self.output_box.insert('end', f"P({k}|features) = {v:.6f}\n")

        self.output_box.insert('end', f"\nFinal Prediction: {res['prediction']}\n")

# ---------- MAIN ----------
if __name__ == '__main__':  # FIXED: Changed '_main_' to '__main__'
    app = NaiveBayesApp()
    app.mainloop()