# NanoVLM-GridAgent-GRPO
Пайплайн дообучения Vision-Language модели (NanoVLM-450M) для управления агентом в визуальной среде MiniGrid-Empty.

Ниже представлен полный текст для твоего файла **README.md** в чистом Markdown-формате. Я объединил описание проекта, инструкции и список зависимостей так, чтобы это выглядело профессионально на GitHub.

---

# NanoVLM GridAgent: Fine-Tuning with SFT and GRPO

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/pytorch-2.0+-orange.svg)
![RL](https://img.shields.io/badge/RL-GRPO-green.svg)
![VLM](https://img.shields.io/badge/VLM-NanoVLM-purple.svg)

Этот проект посвящен адаптации компактной Vision-Language модели (**NanoVLM-222M**) для управления агентом в визуальной среде **MiniGrid-Empty**. В рамках работы реализован полный цикл обучения: от сбора экспертных данных до продвинутого RL-дообучения с использованием метода **GRPO**.

##  Описание проекта

Цель проекта — сравнить различные стратегии дообучения VLM для задач принятия решений на основе визуального ввода:
1. **SFT (Supervised Fine-Tuning)**: Обучение на траекториях, сгенерированных BFS-алгоритмом.
2. **GRPO Direct**: RL-дообучение (Group Relative Policy Optimization) для прямой генерации действий.
3. **GRPO Text + Action**: Обучение модели рассуждению (Chain-of-Thought) перед выбором действия.

##  Основные технологии

- **Model**: [NanoVLM](https://github.com/huggingface/nanoVLM) (SigLIP2 + SmolLM2-360M).
- **Environment**: [MiniGrid-Empty-v0](https://minigrid.farama.org/).
- **RL Algorithm**: GRPO (Group Relative Policy Optimization) — метод из семейства PPO, оптимизированный для LLM/VLM за счет отсутствия модели-критика.
- **Expert**: BFS-планировщик (гарантирует кратчайший путь).

## 📂 Структура репозитория

```text
├── nanoVLM/                # Склонированный репозиторий NanoVLM
├── notebooks/
│   └── train_pipeline.ipynb # Основной Jupyter Notebook с кодом и графиками
├── checkpoints/            # Директория для сохранения весов моделей
├── README.md               # Описание проекта
└── requirements.txt        # Список зависимостей
```

## 🛠 Установка и запуск

### 1. Клонирование репозитория
```bash
git clone https://github.com/your-username/NanoVLM-GridAgent-GRPO.git
cd NanoVLM-GridAgent-GRPO
git clone --depth 1 https://github.com/huggingface/nanoVLM.git
```

### 2. Установка зависимостей
```bash
pip install -r requirements.txt
```

### 3. Запуск
Откройте ноутбук `notebooks/train_pipeline.ipynb` в Google Colab или локально и следуйте инструкциям внутри.

## 🧪 Методология обучения

### Этап 1: SFT (Supervised Fine-Tuning)
- **Данные**: 800+ эпизодов от BFS-эксперта (карты 5x5 и 6x6).
- **Аугментация**: Горизонтальное отражение изображений с инверсией команд поворота (`left` ↔ `right`).
- **Балансировка**: Oversampling редких действий для борьбы с преобладанием команды `forward`.

### Этап 2: GRPO (Прямой вывод)
- **Reward**: +1.0 за достижение цели, -0.01 за каждый шаг.
- **Group Size**: 6 траекторий на итерацию.
- **Advantage**: Вычисляется как нормализованная награда внутри группы (Group Relative).

### Этап 3: GRPO (Текст + Действие)
- **Промпт**: Инструкция генерировать `Observation`, `Plan` и `Action`.
- **CoT**: Модель учится описывать сцену, что улучшает качество визуального внимания.

## 📊 Результаты

| Метод | Env | Success Rate | Avg Return | Примечание |
| :--- | :--- | :--- | :--- | :--- |
| **SFT Baseline** | 5x5 | ~90% | 0.85 | Базовое обучение |
| **SFT Improved** | 6x6 | ~95% | 0.92 | С аугментацией и балансировкой |
| **GRPO Direct** | 5x5 | **100%** | **0.96** | Наилучшая эффективность путей |
| **GRPO Text+Act**| 5x5 | ~92% | 0.88 | Высокая интерпретируемость |

## 💡 Рекомендации по Hardware (A100)

Для обучения на **NVIDIA A100** рекомендуется изменить следующие гиперпараметры в коде для ускорения:
- `batch_size`: 32 (вместо 1)
- `group_size`: 16 (вместо 6)
- `precision`: `torch.bfloat16`
- `num_workers`: 8+

## 📝 Выводы и failure modes

- **Зацикливание**: Модель иногда "зависает", чередуя повороты влево-вправо. Решается через RL и штрафы за длину эпизода.
- **Парсинг формата**: В режиме Text+Action модель может забыть ключевое слово `Action:`. Требуется строгий промпт или штраф за нарушение формата.
- **Масштабируемость**: Переход от 5x5 к 8x8 требует Curriculum Learning для сохранения стабильности GRPO.

---
*Проект выполнен в рамках учебного задания по дообучению VLM агентов.*

---

### Содержимое requirements.txt
Для корректной работы создайте файл `requirements.txt` со следующим списком:
```text
minigrid
gymnasium
torch
torchvision
pillow
transformers
huggingface_hub
safetensors
matplotlib
numpy
tqdm
einops
```
