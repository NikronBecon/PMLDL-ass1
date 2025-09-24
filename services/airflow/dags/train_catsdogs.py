from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="train_catsdogs",
    start_date=datetime(2024, 1, 1),
    schedule_interval=None,
    catchup=False,
    default_args={"retries": 0},
    tags=["ml", "catsdogs"],
):
    prep = BashOperator(
        task_id="prepare_split",
        bash_command="python code/datasets/prepare_catsdogs.py --val-size 0.2 --seed 42",
    )

    train = BashOperator(
        task_id="train_model",
        bash_command="python code/models/train.py",
    )

    prep >> train
