import requests
import os

os.makedirs(
    "data",
    exist_ok=True
)

datasets={

"Housing":
"https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv",

"Cars":
"https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv",

"Insurance":
"https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"

}

for name,url in datasets.items():

    response=requests.get(url)

    filename=name+".csv"

    with open(
        "data/"+filename,
        "wb"
    ) as f:

        f.write(
            response.content
        )

print("Datasets Ready")