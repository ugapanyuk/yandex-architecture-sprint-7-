import os
import spacy
from tqdm import tqdm

src_path = 'data/raw'
file_name = 'source.txt'
vocab_path = 'data/vocab'
kb_path = 'data/knowledge_base'
replace_file_name = 'replaces.txt'
nlp = spacy.load("ru_core_news_sm")
script_directory = os.path.dirname(os.path.abspath(__file__))
delim='-->'
delim_startfile='#'


def load_repl_dict():
    res = dict()
    repl_fn = os.path.join(script_directory, vocab_path, replace_file_name)
    with open(repl_fn, "r", encoding='utf-8') as f1:
        lines = f1.readlines()
        for line in lines:
            tmp = line.strip().split(delim)
            if len(tmp) == 2:
                res[tmp[0]] = tmp[1]
    return res


def process_line(line, repl_dict):
    doc = nlp(line)
    res = line
    for ent in doc.ents:
        key = ent.text
        if key in repl_dict.keys():
            val = str(repl_dict[key])
            res = res.replace(key, val)
    res = res + '\n'
    return res


def create_knowledge_base(repl_dict):
    cnt=0
    fn1 = os.path.join(script_directory, src_path, file_name)
    with open(fn1, "r", encoding='utf-8') as f1:
        lines = f1.readlines()
        for line in tqdm(lines):
            tmp = line.strip()
            if tmp.startswith(delim_startfile):
                # close prev file if opened and begin new file
                if cnt>0:
                    cur_file_object.close()
                cnt+=1    
                tmp2 = tmp.replace(delim_startfile, '').strip()
                tmp3 = tmp2.replace(' ',  '_')
                cur_filename = f"{cnt:02d}_{tmp3}.txt"
                cur_fn = os.path.join(script_directory, kb_path, cur_filename)
                cur_file_object = open(cur_fn, 'w', encoding='utf-8')
            else:
                tmp4 = process_line(tmp, repl_dict)
                cur_file_object.write(tmp4)
        cur_file_object.close()


def main():
    repl_dict = load_repl_dict()
    create_knowledge_base(repl_dict)


if __name__ == '__main__':
    main()

