import os
import spacy
from tqdm import tqdm
from fictional_names import name_generator
names = name_generator.generate_name

def main():
    terms = set()
    src_path = 'data/raw'
    dest_path = 'data/vocab'
    file_name = 'source.txt'
    replace_file_name = 'replaces.txt'
    nlp = spacy.load("ru_core_news_sm")

    script_directory = os.path.dirname(os.path.abspath(__file__))
    fn1 = os.path.join(script_directory, src_path, file_name)
    fn2 = os.path.join(script_directory, dest_path, replace_file_name)
    
    with open(fn2, "w", encoding='utf-8') as f2:
        with open(fn1, "r", encoding='utf-8') as f1:
            lines = f1.readlines()
            for line in tqdm(lines):
                doc = nlp(line)
                for ent in doc.ents:
                    if ent.text not in terms:
                        terms.add(ent.text)
                        if ent.label_ == 'PER':
                            rp = names(style='elven', library=True)
                        else:
                            rp = names(style='aztec').split(' ')[0]
                        f2.write(f"{ent.text}-->{rp}\n")


if __name__ == '__main__':
    main()

