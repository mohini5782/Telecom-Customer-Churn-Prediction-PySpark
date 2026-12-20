"""Run from the repository root with python train.py."""
from pathlib import Path
import json
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, Imputer, VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

spark = SparkSession.builder.master("local[2]").appName("Churn").config(
    "spark.sql.shuffle.partitions", "4").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
# Read and profile
df = spark.read.csv("data/churn.csv", header=True, inferSchema=True)
counts = df.rdd.map(lambda row: (row.Churn, 1)).reduceByKey(lambda a,b: a+b).collect()
print("Churn counts", sorted(counts))
df.groupBy("Contract").agg(F.count("*").alias("customers"),
    F.avg((F.col("Churn") == "Yes").cast("double")).alias("churn_rate")).show()
df = df.withColumn("label", (F.col("Churn") == "Yes").cast("double"))

# Split before fitting preprocessing
train, valid, test = df.randomSplit([0.6, 0.2, 0.2], seed=100)
numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
cats = [c for c in df.columns if c not in numeric + ["Churn", "label"]]
indexed = [c + "_id" for c in cats]
prep = Pipeline(stages=[
    Imputer(inputCols=["TotalCharges"], outputCols=["charges"]),
    StringIndexer(inputCols=cats, outputCols=indexed, handleInvalid="keep"),
    VectorAssembler(inputCols=indexed + ["tenure","MonthlyCharges","charges"], outputCol="features")
]).fit(train)
def features(frame):
    return prep.transform(frame).select("features","label").cache()

# Select depth using validation ROC AUC
training, validation = features(train), features(valid)
auc = BinaryClassificationEvaluator(rawPredictionCol="probability", metricName="areaUnderROC")
best_auc = -1
scores = {}
for depth in [2, 4, 6, 8, 10]:
    tree = DecisionTreeClassifier(maxDepth=depth, seed=100).fit(training)
    score = auc.evaluate(tree.transform(validation))
    scores[str(depth)] = score
    if score > best_auc:
        best_auc, best = score, tree

# Evaluate the selected tree once on held-out records
pred = best.transform(features(test)).cache()
matrix = {(int(r.label), int(r.prediction)): r["count"]
          for r in pred.groupBy("label", "prediction").count().collect()}
tn, fp, fn, tp = [matrix.get(k, 0) for k in [(0,0),(0,1),(1,0),(1,1)]]
results = dict(split_sizes=[training.count(), validation.count(), tn+fp+fn+tp],
               validation_auc=scores, max_depth=best.getMaxDepth(),
               test_auc=auc.evaluate(pred), precision=tp/max(1,tp+fp),
               recall=tp/max(1,tp+fn), tn=tn, fp=fp, fn=fn, tp=tp,
               importance=dict(zip(cats+numeric, best.featureImportances.toArray().tolist())))
print(json.dumps(results, indent=2))
Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps(results, indent=2))
spark.stop()
