#Prueba_VSC

# %%
import pandas as pd
import seaborn as sns 
import matplotlib.pyplot as plt
import numpy as np

# %%
# Cargar dataset de ejemplo
df = sns.load_dataset("titanic")

# %%
# Vista rápida de datos
df.head()   


# %%
# Info general
df.info()

# %%
# Estadísticas
df.describe()


# %%
# Visualización: distribución de edades

df["survived"].value_counts()

# %%
supervivientes = df[df["survived"] ==1 ]
supervivientes.head()

sns.histplot(supervivientes["age"], kde=True)
plt.show()
# %%

#sns.histplot(df["age"], kde=True)
sns.histplot(data=df, x="age", hue="survived", kde=True, element="step")



# %%
sns.histplot(data=df, 
            x="age",
            hue="survived", 
            kde=True,
            element="step",
            stat="percent",
            common_norm=False
)

# %%
df.describe()

df["pclass"].value_counts()

primera = df[df["pclass"] == 1]
segunda = df[df["pclass"] == 2]
tercera = df[df["pclass"] == 3]


fig, axes = plt.subplots(1, 3, figsize=(15, 5))  # 1 fila, 3 columnas

sns.histplot(data=primera,x="age",hue="survived",kde=True,element="step",stat="percent",common_norm=False, ax=axes[0])
axes[0].set_title("Primera clase (edad)")

sns.histplot(data=segunda,x="age",hue="survived",kde=True,element="step",stat="percent",common_norm=False, ax=axes[1])
axes[1].set_title("Segunda clase (edad)")

sns.histplot(data=tercera,x="age",hue="survived",kde=True,element="step",stat="percent",common_norm=False, ax=axes[2])
axes[2].set_title("Tercera clase (edad)")

plt.tight_layout()
plt.show()

# %%

df.head()

#%%
df["mujer_niño"] = np.where((df["age"]<18) | (df["sex"]=="female") , 1,0 )

# %%

sns.barplot(
    data=df,
    x="pclass",        # clases
    y="survived",      # proporción de supervivencia (se calcula como media)
    hue="mujer_niño"
)

plt.ylabel("Tasa de supervivencia")
plt.xlabel("Clase")
plt.title("Supervivencia por clase y mujer/niño")
plt.show()


# %%

for i in df["pclass"].unique():
    supervivientes = df[(df["survived"] == 1) & (df["pclass"] == i) ]
    no_supervivientes = df[(df["survived"] == 0) & (df["pclass"] == i)]

    print(f"Clase: {i}",
           f"Supervivientes: {len(supervivientes)}",
           f"No supervivientes: {len(no_supervivientes)}")



# %%
   
for i in sorted(df["pclass"].unique()):
    for sexo in df["sex"].unique():
            supervivientes = df[(df["survived"] == 1) & (df["pclass"] == i) & (df["sex"]== sexo )]
            no_supervivientes = df[(df["survived"] == 0) & (df["pclass"] == i) & (df["sex"]== sexo)]
            print(
            f"Clase: {i}",
            f"Sexo: {sexo} - Supervivientes: {len(supervivientes)}",
            f"Sexo: {sexo} - No supervivientes: {len(no_supervivientes)}")            





# %%
# Conteos
tab = pd.crosstab(index=[df["pclass"], df["sex"]],
                  columns=df["survived"],
                  margins=True, margins_name="Total")

print(tab)

tab_pct = pd.crosstab(index=[df["pclass"], df["sex"]],
                      columns=df["survived"],
                      normalize="index")
print(tab_pct)

# %%
res = df.groupby(["pclass", "sex", "survived"]).size().unstack(fill_value=0)
print(res)


# %%

for i in sorted(df["pclass"].unique()):
     sexos = df.loc[df["pclass"]== i, "sex"].dropna().unique()
     for sexo in sexos:
            supervivientes = df[(df["survived"] == 1) & (df["pclass"] == i) & (df["sex"] == sexo)]
            no_supervivientes = df[(df["survived"] == 0) & (df["pclass"] == i) & (df["sex"] == sexo)]
            tasa_supervivencia = len(supervivientes) / (len(supervivientes) + len(no_supervivientes))*100
            tasa_supervivencia2 = round(tasa_supervivencia, 2)
            print(f"Clase: {i}",
            f"Sexo: {sexo} - Supervivientes: {len(supervivientes)} y tasa de supervivencia: {tasa_supervivencia2}%",
            f"Sexo: {sexo} - No supervivientes: {len(no_supervivientes)}")



        
# %%

tab_pct = pd.crosstab(index = [df["pclass"], df["sex"]],
                      columns = df["survived"],
                      normalize = "index")
print(tab_pct)


# %%

sns.barplot(
    data=df,
    x="pclass",        # clases
    y="survived",      # proporción de supervivencia (se calcula como media)
    hue="sex"
)
# %%
