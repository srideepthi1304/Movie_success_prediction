import os
import pickle
import webbrowser
from tkinter import *
from tkinter import filedialog, messagebox, simpledialog
import tkinter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.naive_bayes import GaussianNB
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn_extensions.extreme_learning_machines.elm import GenELMClassifier
from sklearn_extensions.extreme_learning_machines.random_layer import (
    MLPRandomLayer,
    RBFRandomLayer,
)

global filename, le1, le2, le3, le4, le5, le6, le7, le8, le9, le10, le11, le12
global X, Y
global dataset
global main
global text
global X_train, X_test, y_train, y_test, predict_cls
global classifier

model_metrics = {}
sc = StandardScaler()
predict_cls = None

main = tkinter.Tk()
main.title(
    "Movie Success Prediction Using Naïve Bayes, Logistic Regression and Support Vector Machine"
)
main.geometry("1300x1200")


def uploadDataset():
    global filename
    global dataset
    text.delete("1.0", END)
    filename = filedialog.askopenfilename(initialdir="Dataset")
    text.insert(END, filename + " loaded\n\n")
    dataset = pd.read_csv(filename)
    dataset.fillna(0, inplace=True)
    text.insert(END, "Dataset before preprocessing\n\n")
    text.insert(END, str(dataset.head()))
    bins = [1, 3, 6, 10]
    labels = ["FLOP", "AVG", "HIT"]
    dataset["classlabel"] = pd.cut(
        dataset["imdb_score"], bins=bins, labels=labels
    )
    text.update_idletasks()
    label = dataset.groupby("classlabel").size()
    label.plot(kind="bar")
    plt.xlabel("Categories")
    plt.ylabel("Number of Movies")
    plt.title("Categorization of Movies")
    plt.show()


def trainTest():
    global X, Y, le1, le2, le3, le4, le5, le6, le7, le8, le9, le10, le11, le12
    global dataset
    global X_train, X_test, y_train, y_test
    text.delete("1.0", END)
    dataset.drop(columns=["movie_title", "movie_imdb_link"], inplace=True)
    le1 = LabelEncoder()
    le2 = LabelEncoder()
    le3 = LabelEncoder()
    le4 = LabelEncoder()
    le5 = LabelEncoder()
    le6 = LabelEncoder()
    le7 = LabelEncoder()
    le8 = LabelEncoder()
    le9 = LabelEncoder()
    le10 = LabelEncoder()
    le11 = LabelEncoder()
    le12 = LabelEncoder()
    cols = [
        "color",
        "director_name",
        "actor_2_name",
        "genres",
        "actor_1_name",
        "actor_3_name",
        "plot_keywords",
        "language",
        "country",
        "content_rating",
        "title_year",
        "aspect_ratio",
    ]
    dataset[cols[0]] = pd.Series(
        le1.fit_transform(dataset[cols[0]].astype(str))
    )
    dataset[cols[1]] = pd.Series(
        le2.fit_transform(dataset[cols[1]].astype(str))
    )
    dataset[cols[2]] = pd.Series(
        le3.fit_transform(dataset[cols[2]].astype(str))
    )
    dataset[cols[3]] = pd.Series(
        le4.fit_transform(dataset[cols[3]].astype(str))
    )
    dataset[cols[4]] = pd.Series(
        le5.fit_transform(dataset[cols[4]].astype(str))
    )
    dataset[cols[5]] = pd.Series(
        le6.fit_transform(dataset[cols[5]].astype(str))
    )
    dataset[cols[6]] = pd.Series(
        le7.fit_transform(dataset[cols[6]].astype(str))
    )
    dataset[cols[7]] = pd.Series(
        le8.fit_transform(dataset[cols[7]].astype(str))
    )
    dataset[cols[8]] = pd.Series(
        le9.fit_transform(dataset[cols[8]].astype(str))
    )
    dataset[cols[9]] = pd.Series(
        le10.fit_transform(dataset[cols[9]].astype(str))
    )
    dataset[cols[10]] = pd.Series(
        le11.fit_transform(dataset[cols[10]].astype(str))
    )
    dataset[cols[11]] = pd.Series(
        le12.fit_transform(dataset[cols[11]].astype(str))
    )
    Y = dataset["classlabel"].ravel()
    dataset.drop(columns=["classlabel"], inplace=True)
    dataset.drop(
        columns=[
            "cast_total_facebook_likes",
            "num_critic_for_reviews",
            "imdb_score",
        ],
        inplace=True,
    )
    dataset = dataset.values
    X = dataset[:, 0 : dataset.shape[1]]
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    print(Y)
    print(X)
    X = sc.fit_transform(X)
    text.insert(END, "Dataset after features normalization\n\n")
    text.insert(END, str(X) + "\n\n")
    text.insert(END, "Total records found in dataset : " + str(X.shape[0]) + "\n")
    text.insert(END, "Total features found in dataset: " + str(X.shape[1]) + "\n\n")
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
    text.insert(END, "Dataset Train and Test Split\n\n")
    text.insert(
        END,
        "80% dataset records used to train ML algorithms : "
        + str(X_train.shape[0])
        + "\n",
    )
    text.insert(
        END,
        "20% dataset records used to train ML algorithms : "
        + str(X_test.shape[0])
        + "\n",
    )


def calculateMetrics(algorithm, predict, y_test):
    global model_metrics
    a = accuracy_score(y_test, predict) * 100
    p = precision_score(y_test, predict, average="macro", zero_division=0) * 100
    r = recall_score(y_test, predict, average="macro", zero_division=0) * 100
    f = f1_score(y_test, predict, average="macro", zero_division=0) * 100

    model_metrics[algorithm] = {"accuracy": a, "precision": p, "recall": r, "f1": f}

    text.insert(END, algorithm + " Accuracy  :  " + str(a) + "\n")
    text.insert(END, algorithm + " Precision : " + str(p) + "\n")
    text.insert(END, algorithm + " Recall    : " + str(r) + "\n")
    text.insert(END, algorithm + " FScore     : " + str(f) + "\n\n")


def runLogisticRegression():
    global predict_cls
    if os.path.exists("model/lr.txt"):
        with open("model/lr.txt", "rb") as file:
            lr = pickle.load(file)
    else:
        lr = LogisticRegression(max_iter=5000)
        lr.fit(X_train, y_train)
        with open("model/lr.txt", "wb") as file:
            pickle.dump(lr, file)

    predict = lr.predict(X_test)
    predict_cls = lr
    calculateMetrics("Logistic Regression", predict, y_test)


def runNaiveBayes():
    global X_train, X_test, y_train, y_test, predict_cls
    text.delete("1.0", END)

    cls = GaussianNB()
    cls.fit(X_train, y_train)
    predict = cls.predict(X_test)
    predict_cls = cls
    calculateMetrics("Naive Bayes", predict, y_test)


def runSVM():
    global X_train, y_train, X_test, y_test, predict_cls
    cls = svm.SVC()
    cls.fit(X_train, y_train)
    predict = cls.predict(X_test)
    predict_cls = cls
    calculateMetrics("Support Vector Machine", predict, y_test)


def runELM():
    global predict_cls
    if os.path.exists("model/elm.txt"):
        with open("model/elm.txt", "rb") as file:
            elm = pickle.load(file)
    else:
        srhl_tanh = MLPRandomLayer(n_hidden=4700, activation_func="tanh")
        elm = GenELMClassifier(hidden_layer=srhl_tanh)
        elm.fit(X_train, y_train)
        with open("model/elm.txt", "wb") as file:
            pickle.dump(elm, file)

    predict = elm.predict(X_test)
    predict_cls = elm
    calculateMetrics("Extension Extreme Learning Machine", predict, y_test)


def predict():
    global predict_cls, le1, le2, le3, le4, le5, le6, le7, le8, le9, le10, le11, le12, sc
    if predict_cls is None:
        messagebox.showerror("Error", "Please run a machine learning algorithm first!")
        return
    text.delete("1.0", END)
    filename = filedialog.askopenfilename(initialdir="Dataset")
    text.insert(END, filename + " loaded\n\n")
    dataset = pd.read_csv(filename, encoding="iso-8859-1")
    dataset.fillna(0, inplace=True)
    bins = [1, 3, 6, 10]
    labels = ["FLOP", "AVG", "HIT"]
    dataset["classlabel"] = pd.cut(
        dataset["imdb_score"], bins=bins, labels=labels
    )
    dataset.drop(columns=["movie_title", "movie_imdb_link"], inplace=True)
    cols = [
        "color",
        "director_name",
        "actor_2_name",
        "genres",
        "actor_1_name",
        "actor_3_name",
        "plot_keywords",
        "language",
        "country",
        "content_rating",
        "title_year",
        "aspect_ratio",
    ]
    dataset[cols[0]] = pd.Series(le1.transform(dataset[cols[0]].astype(str)))
    dataset[cols[1]] = pd.Series(le2.transform(dataset[cols[1]].astype(str)))
    dataset[cols[2]] = pd.Series(le3.transform(dataset[cols[2]].astype(str)))
    dataset[cols[3]] = pd.Series(le4.transform(dataset[cols[3]].astype(str)))
    dataset[cols[4]] = pd.Series(le5.transform(dataset[cols[4]].astype(str)))
    dataset[cols[5]] = pd.Series(le6.transform(dataset[cols[5]].astype(str)))
    dataset[cols[6]] = pd.Series(le7.transform(dataset[cols[6]].astype(str)))
    dataset[cols[7]] = pd.Series(le8.transform(dataset[cols[7]].astype(str)))
    dataset[cols[8]] = pd.Series(le9.transform(dataset[cols[8]].astype(str)))
    dataset[cols[9]] = pd.Series(le10.transform(dataset[cols[9]].astype(str)))
    dataset[cols[10]] = pd.Series(le11.transform(dataset[cols[10]].astype(str)))  # Fixed fit_transform bug here
    dataset[cols[11]] = pd.Series(le12.transform(dataset[cols[11]].astype(str)))
    dataset.drop(
        columns=[
            "cast_total_facebook_likes",
            "num_critic_for_reviews",
            "imdb_score",
            "classlabel",
        ],
        inplace=True,
    )
    dataset = dataset.values
    XX = sc.transform(dataset)

    prediction = predict_cls.predict(XX)
    print(prediction)
    for i in range(len(prediction)):
        text.insert(
            END,
            "Test DATA : "
            + str(dataset[i])
            + " ===> PREDICTED AS "
            + prediction[i]
            + "\n\n",
        )


def graph():
    global model_metrics
    nb = model_metrics.get(
        "Naive Bayes", {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0}
    )
    lr = model_metrics.get(
        "Logistic Regression",
        {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0},
    )
    svm_m = model_metrics.get(
        "Support Vector Machine",
        {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0},
    )
    elm = model_metrics.get(
        "Extension Extreme Learning Machine",
        {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0},
    )

    output = "<html><body><table align=center border=1><tr><th>Algorithm Name</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>FSCORE</th></tr>"
    output += f"<tr><td>Naive Bayes</td><td>{nb['accuracy']:.2f}</td><td>{nb['precision']:.2f}</td><td>{nb['recall']:.2f}</td><td>{nb['f1']:.2f}</td></tr>"
    output += f"<tr><td>Logistic Regression</td><td>{lr['accuracy']:.2f}</td><td>{lr['precision']:.2f}</td><td>{lr['recall']:.2f}</td><td>{lr['f1']:.2f}</td></tr>"
    output += f"<tr><td>SVM</td><td>{svm_m['accuracy']:.2f}</td><td>{svm_m['precision']:.2f}</td><td>{svm_m['recall']:.2f}</td><td>{svm_m['f1']:.2f}</td></tr>"
    output += f"<tr><td>Extension ELM</td><td>{elm['accuracy']:.2f}</td><td>{elm['precision']:.2f}</td><td>{elm['recall']:.2f}</td><td>{elm['f1']:.2f}</td></tr>"
    output += "</table></body></html>"

    f = open("table.html", "w")
    f.write(output)
    f.close()
    webbrowser.open("table.html", new=2)

    graph_data = [
        ["Naive Bayes", "Accuracy", nb["accuracy"]],
        ["Naive Bayes", "Precision", nb["precision"]],
        ["Naive Bayes", "Recall", nb["recall"]],
        ["Naive Bayes", "F1 Score", nb["f1"]],
        ["Logistic Regression", "Accuracy", lr["accuracy"]],
        ["Logistic Regression", "Precision", lr["precision"]],
        ["Logistic Regression", "Recall", lr["recall"]],
        ["Logistic Regression", "F1 Score", lr["f1"]],
        ["SVM", "Accuracy", svm_m["accuracy"]],
        ["SVM", "Precision", svm_m["precision"]],
        ["SVM", "Recall", svm_m["recall"]],
        ["SVM", "F1 Score", svm_m["f1"]],
        ["Extension ELM", "Accuracy", elm["accuracy"]],
        ["Extension ELM", "Precision", elm["precision"]],
        ["Extension ELM", "Recall", elm["recall"]],
        ["Extension ELM", "F1 Score", elm["f1"]],
    ]

    df = pd.DataFrame(
        graph_data, columns=["Algorithms", "Performance Output", "Value"]
    )
    pivot_df = df.pivot(
        index="Algorithms", columns="Performance Output", values="Value"
    )
    pivot_df.plot(kind="bar", figsize=(10, 6))
    plt.title("Model Performance Metrics Comparison")
    plt.ylabel("Percentage (%)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()


font = ("times", 16, "bold")
title = Label(
    main,
    text="Movie Success Prediction Using Naïve Bayes, Logistic Regression and Support Vector Machine",
)
title.config(bg="greenyellow", fg="dodger blue")
title.config(font=font)
title.config(height=3, width=120)
title.place(x=0, y=5)

font1 = ("times", 12, "bold")
text = Text(main, height=20, width=150)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50, y=120)
text.config(font=font1)


font1 = ("times", 13, "bold")
uploadButton = Button(
    main, text="Upload & Preprocess Dataset", command=uploadDataset
)
uploadButton.place(x=50, y=550)
uploadButton.config(font=font1)

traintestButton = Button(
    main, text="Generate Train & Test Model", command=trainTest
)
traintestButton.place(x=330, y=550)
traintestButton.config(font=font1)

lrButton = Button(main, text="Run Naive Bayes Algorithm", command=runNaiveBayes)
lrButton.place(x=630, y=550)
lrButton.config(font=font1)

mlpButton = Button(
    main, text="Run Logistic Regression Algorithm", command=runLogisticRegression
)
mlpButton.place(x=920, y=550)
mlpButton.config(font=font1)

nbButton = Button(main, text="Run SVM Algorithm", command=runSVM)
nbButton.place(x=50, y=600)
nbButton.config(font=font1)

elmButton = Button(
    main, text="Extension Extreme Learning Machine Algorithm", command=runELM
)
elmButton.place(x=330, y=600)
elmButton.config(font=font1)

adaboostButton = Button(
    main, text="Predict Movie Success from Test Data", command=predict
)
adaboostButton.place(x=730, y=600)
adaboostButton.config(font=font1)

dtButton = Button(main, text="Comparison Graph", command=graph)
dtButton.place(x=1050, y=600)
dtButton.config(font=font1)

main.config(bg="LightSkyBlue")
main.mainloop()
