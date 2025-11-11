import os
import time
import uuid
import torch
import argparse
import numpy as np
import faiss
import pickle
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader


model_name = 'intfloat/multilingual-e5-small'


def load_documents(kb_path):
    documents = []
    print('Загрузка документов ...')
    try:
        for file in os.listdir(kb_path):
            if file.endswith(".txt"):
                file_path = os.path.join(kb_path, file)
                loader = TextLoader(file_path, encoding='utf-8')
                documents.extend(loader.load())
        print(f'Загружено {len(documents)} документов из {kb_path}.')
    except Exception as e:
        print(f'Ошибка при загрузке документов: {e}')
    return documents


def build_chunks(documents, model_name):
    print('Создание чанков ...')
    try:
        # Проверка GPU
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cuda':
            print(f'Используется GPU: {torch.cuda.get_device_name(0)}')
        else:
            print('GPU недоступен!!!')
            exit()

        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': device}  
        )
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=100,
            separators=["\n\n", "\n", " ", ""] 
        )
        
        all_chunks = []
        for doc in documents:
            single_doc_chunks = text_splitter.split_documents([doc])
            doc_id = str(uuid.uuid4())  
            for i, chunk in enumerate(single_doc_chunks):
                chunk.metadata["chunk_id"] = i
                chunk.metadata["document_id"] = doc_id
                source_filename = os.path.basename(chunk.metadata["source"])
                title, _ = os.path.splitext(source_filename)
                chunk.metadata["title"] = title
            all_chunks.extend(single_doc_chunks)
        
        print(f'Создано {len(all_chunks)} чанков.')
        return embeddings, all_chunks
    except Exception as e:
        print(f'Ошибка при создании чанков: {e}')
        raise


def build_index(embeddings, all_chunks, index_path):
    print('Построение/обновление индекса Faiss ...')
    try:
        faiss_index_path = os.path.join(index_path, 'faiss_index.bin')
        metadata_path = os.path.join(index_path, 'metadata.pkl')

        # Проверяем, существует ли индекс
        if os.path.exists(faiss_index_path):
            print('Загрузка существующего индекса...')
            index = faiss.read_index(faiss_index_path)
            with open(metadata_path, 'rb') as f:
                data = pickle.load(f)
                existing_metadatas = data['metadatas']
                existing_chunks = data['chunks']
        else:
            print('Создание нового индекса...')
            sample_embedding = embeddings.embed_query(all_chunks[0].page_content)
            dimension = len(sample_embedding)
            index = faiss.IndexFlatL2(dimension)
            existing_metadatas = []
            existing_chunks = []
        
        print(f'Генерация эмбеддингов для {len(all_chunks)} новых чанков...')
        
        # Получаем эмбеддинги для новых чанков
        docs = [chunk.page_content for chunk in all_chunks]
        embeddings_array = np.array(embeddings.embed_documents(docs), dtype='float32')
        
        # Добавляем новые эмбеддинги в индекс
        index.add(embeddings_array)
        print(f'Добавлено {len(embeddings_array)} новых векторов в индекс.')
        
        # Обновляем метаданные
        all_metadatas = existing_metadatas + [chunk.metadata for chunk in all_chunks]
        all_chunks_content = existing_chunks + docs
        
        # Сохраняем обновленный индекс
        faiss.write_index(index, faiss_index_path)
        print(f'Индекс обновлен в {faiss_index_path}')
        
        # Сохраняем обновленные метаданные
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'metadatas': all_metadatas,
                'chunks': all_chunks_content
            }, f)
        
        print(f'Всего векторов в индексе: {index.ntotal}')
    except Exception as e:
        print(f'Ошибка при построении индекса: {e}')
        raise


def main():
    script_directory = os.path.dirname(os.path.abspath(__file__))
    
    # Парсинг аргументов командной строки
    parser = argparse.ArgumentParser(description='Скрипт для векторизации базы знаний и создания Faiss индекса.')
    parser.add_argument('--kb_path', default='data/knowledge_base', help='Путь к каталогу с текстовыми файлами (относительно скрипта)')
    parser.add_argument('--index_path', default='data/index', help='Путь к каталогу для индекса (относительно скрипта)')
    args = parser.parse_args()
    
    # Преобразуем пути в абсолютные
    kb_path = os.path.abspath(os.path.join(script_directory, args.kb_path))
    index_path = os.path.abspath(os.path.join(script_directory, args.index_path))
    
    # Основная загрузка
    start_time = time.time()
    documents = load_documents(kb_path)
    
    chunk_start = time.time()
    embeddings, all_chunks = build_chunks(documents, model_name)
    print(f'Время на создание чанков: {time.time() - chunk_start:.2f} сек.')
    
    index_start = time.time()
    build_index(embeddings, all_chunks, index_path)
    print(f'Время на создание индекса: {time.time() - index_start:.2f} сек.')

    end_time = time.time()
    total_time = end_time - start_time
    print(f"Общее время: {total_time:.2f} сек.")

if __name__ == "__main__":
    main()
