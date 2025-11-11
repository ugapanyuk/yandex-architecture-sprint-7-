import os
import time
import torch
import argparse
import yaml
import pickle
import faiss
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings


model_name = 'intfloat/multilingual-e5-small'


def load_tests(yaml_path):
    """Загружает тесты из YAML-файла."""
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f'YAML-файл не найден: {yaml_path}')   
    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            tests = yaml.safe_load(f)
        print(f'Загружено {len(tests)} тестов из {yaml_path}.')
        return tests
    except Exception as e:
        print(f'Ошибка при загрузке YAML: {e}')
        raise


def check_index(index_path, tests, k=3):
    print('Проверка индекса ...')
    try:
        if not os.path.exists(index_path):
            raise FileNotFoundError(f'Директория индекса {index_path} не существует.')

        faiss_index_path = os.path.join(index_path, 'faiss_index.bin')
        metadata_path = os.path.join(index_path, 'metadata.pkl')
        
        if not os.path.exists(faiss_index_path):
            raise FileNotFoundError(f'Файл индекса {faiss_index_path} не существует.')
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f'Файл метаданных {metadata_path} не существует.')

        # Проверка GPU
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cuda':
            print(f'Используется GPU: {torch.cuda.get_device_name(0)}')
        else:
            print('GPU недоступен.')

        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': device}
        )
        
        # Загрузка FAISS-индекса
        index = faiss.read_index(faiss_index_path)
        
        # Загрузка метаданных
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
            metadatas = data['metadatas']
            chunks = data['chunks']
        
        # Проверка количества документов в индексе
        doc_count = index.ntotal
        if doc_count == 0:
            print('Индекс пуст.')
        else:
            print(f'В индексе {doc_count} векторов (чанков).')
        
        for test in tests:
            name = test['name']
            query = test['question']
            print(f'\n>>> ТЕСТ: {name}')
            print(f'>>> ВОПРОС: {query}')
            
            start_time = time.time()
            
            # Генерация эмбеддинга для запроса
            query_emb = embeddings.embed_query(query)
            query_emb_array = np.array([query_emb], dtype='float32')
            
            # Поиск в FAISS (возвращает distances и indices)
            distances, indices = index.search(query_emb_array, k)
            
            if not indices.any():
                print("Нет результатов.")
                continue
            
            print("Найдено чанков:")
            for i, idx in enumerate(indices[0]):
                # FAISS возвращает -1, если результатов меньше k
                if idx == -1:  
                    continue
                score = distances[0][i]  
                metadata = metadatas[idx]
                content = chunks[idx]
                
                print(f"  ******** Результат {i+1} (Score: {score:.4f}) ********")
                print(f"  ID чанка: {metadata.get('chunk_id', 'N/A')}")
                print(f"  ID документа: {metadata.get('document_id', 'N/A')}")
                print(f"  Файл: {metadata.get('source', 'N/A')}")
                print(f"  Заголовок: {metadata.get('title', 'N/A')}")
                # Обрезаем контент для читаемости (первые 150 символов)
                truncated_content = content[:150] + "..." if len(content) > 150 else content
                print(f"  Текст: \"{truncated_content}\"")
            
            print(f"Время выполнения запроса: {time.time() - start_time:.2f} сек.")
    
    except Exception as e:
        print(f'Ошибка при проверке индекса: {e}')
        raise

def main():
    # Парсинг аргументов
    parser = argparse.ArgumentParser(description='Скрипт для проверки индекса FAISS на тестах из YAML.')
    parser.add_argument('--index_path', default='data/index', help='Путь к директории индекса (относительно скрипта)')
    parser.add_argument('--yaml_file', default='test_knowledgebase.yaml', help='Имя YAML-файла в data/query')
    parser.add_argument('--k', type=int, default=3, help='Количество возвращаемых результатов')
    args = parser.parse_args()
    
    # Абсолютные пути
    script_directory = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.abspath(os.path.join(script_directory, args.index_path))
    yaml_dir = os.path.join(script_directory, 'data/query')
    yaml_path = os.path.join(yaml_dir, args.yaml_file)
    
    # Загрузка тестов из YAML
    tests = load_tests(yaml_path)
    
    # Проверка индекса
    check_index(index_path, tests, args.k)

if __name__ == "__main__":
    main()
