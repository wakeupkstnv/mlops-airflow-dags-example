from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.bash import BashOperator
from airflow.utils.trigger_rule import TriggerRule
from datetime import datetime, timedelta
import mlflow
import mlflow.sklearn
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import numpy as np
from minio import Minio
import boto3
import os
import tempfile

default_args = {
    'owner': 'data-scientist',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'ml_pipeline_with_mlflow',
    default_args=default_args,
    description='ML Pipeline with MLflow tracking and MinIO storage',
    schedule_interval=None,  # Manual trigger
    catchup=False,
)

def create_sample_dataset(**context):
    """Создаёт и сохраняет датасет в MinIO"""
    print("📊 Создаю пример датасета...")

    # Создаём синтетический датасет
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        random_state=42
    )

    # Преобразуем в DataFrame
    columns = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=columns)
    df['target'] = y

    print(f"✅ Датасет создан: {df.shape}")

    # Сохраняем локально
    local_file = '/tmp/dataset.csv'
    df.to_csv(local_file, index=False)

    # Загружаем в MinIO
    s3_client = boto3.client(
        's3',
        endpoint_url='http://minio:9000',
        aws_access_key_id='minio',
        aws_secret_access_key='minio123',
        region_name='us-east-1'
    )

    bucket_name = 'mlflow-artifacts'
    s3_key = 'datasets/sample_dataset.csv'

    # Создаём bucket если не существует
    try:
        s3_client.head_bucket(Bucket=bucket_name)
    except:
        s3_client.create_bucket(Bucket=bucket_name)

    # Загружаем файл
    s3_client.upload_file(local_file, bucket_name, s3_key)

    print(f"✅ Датасет загружен в MinIO: s3a://{bucket_name}/{s3_key}")
    context['task_instance'].xcom_push(key='dataset_path', value=f"s3a://{bucket_name}/{s3_key}")

    return f"s3a://{bucket_name}/{s3_key}"

def train_model(**context):
    """Обучает модель и логирует в MLflow"""
    print("🤖 Обучаю модель...")

    # Получаем путь к датасету из предыдущей задачи
    dataset_path = context['task_instance'].xcom_pull(task_ids='create_dataset', key='dataset_path')

    # Настраиваем MLflow
    mlflow.set_tracking_uri("http://mlflow:5000")
    # Используем локальный artifacts store для UI совместимости
    mlflow.set_experiment("sample_ml_pipeline")

    with mlflow.start_run():
        # Параметры модели
        n_estimators = 100
        max_depth = 10
        random_state = 42

        # Логируем параметры
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)

        # Создаём синтетический датасет для обучения (в реальности загружали бы из MinIO)
        X, y = make_classification(
            n_samples=1000,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=random_state
        )

        # Разделяем на train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_state
        )

        # Обучаем модель
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )

        model.fit(X_train, y_train)

        # Предсказания
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        # Логируем метрики
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("train_samples", len(X_train))
        mlflow.log_metric("test_samples", len(X_test))

        # Логируем модель
        mlflow.sklearn.log_model(model, "model")

        print(f"Accuracy: {accuracy:.4f}")
        print("📈 Метрики залогированы в MLflow")

        # Регистрируем модель в Model Registry
        model_name = "sample_rf_classifier"
        model_uri = f"runs:/{mlflow.active_run().info.run_id}/model"

        try:
            # Регистрируем модель (автоматически создаст registered model если не существует)
            model_version = mlflow.register_model(model_uri, model_name)
            print(f"📦 Модель зарегистрирована в Model Registry: {model_name} v{model_version.version}")

            # Можно также обновить описание модели
            client = mlflow.tracking.MlflowClient()
            client.update_registered_model(
                name=model_name,
                description="Random Forest classifier trained on synthetic dataset"
            )
            client.update_model_version(
                name=model_name,
                version=model_version.version,
                description="Initial version trained with default parameters"
            )

        except Exception as e:
            print(f"⚠️  Не удалось зарегистрировать модель: {e}")
            print("Возможно Model Registry не настроен или версия MLflow не поддерживает эту функцию")

        # Сохраняем модель в MinIO через MLflow
        run_id = mlflow.active_run().info.run_id
        context['task_instance'].xcom_push(key='model_run_id', value=run_id)
        context['task_instance'].xcom_push(key='model_name', value=model_name)

        return run_id

def evaluate_model(**context):
    """Оценивает модель"""
    print("📊 Оцениваю модель...")

    run_id = context['task_instance'].xcom_pull(task_ids='train_model', key='model_run_id')

    # В реальном проекте здесь была бы дополнительная валидация
    print(f"✅ Модель оценена. Run ID: {run_id}")

    return "Evaluation complete"

def check_success(**context):
    """Проверяет успешность пайплайна"""
    run_id = context['task_instance'].xcom_pull(task_ids='train_model', key='model_run_id')
    if run_id:
        return 'success_notification'
    else:
        return 'failure_notification'

# Задачи
create_dataset = PythonOperator(
    task_id='create_dataset',
    python_callable=create_sample_dataset,
    dag=dag,
)

train_model = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag,
)

evaluate_model = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=dag,
)

check_status = BranchPythonOperator(
    task_id='check_pipeline_status',
    python_callable=check_success,
    dag=dag,
)

success_notification = BashOperator(
    task_id='success_notification',
    bash_command='echo "🎉 Pipeline completed successfully!"',
    dag=dag,
)

failure_notification = BashOperator(
    task_id='failure_notification',
    bash_command='echo "❌ Pipeline failed!"',
    dag=dag,
)

# Зависимости
create_dataset >> train_model >> evaluate_model >> check_status
check_status >> [success_notification, failure_notification]
