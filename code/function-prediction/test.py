import os
os .environ ["CUDA_VISIBLE_DEVICES"]="0"

import json
import torch
import nltk
import re
import time
import requests
import gc
import numpy as np
from statistics import mean
from nltk .translate .bleu_score import sentence_bleu ,SmoothingFunction
from nltk .tokenize import word_tokenize
from rouge_score import rouge_scorer
from bert_score import score as bert_score_score
from peft import PeftModel
from transformers import LlamaForCausalLM ,LlamaTokenizer ,AutoModelForCausalLM ,AutoTokenizer


BASE_MODEL_PATH ="/workspace/vicuna1/contrast/Llama-2-7b-chat-hf"
LORA_ADAPTER_PATH ="/workspace/vicuna1/contrast/model-newsplit"
GALACTICA_PATH ="/workspace/vicuna1/contrast/galactica-6.7b"
TEST_DATA_PATH ="test_function-prediction.json"


DEFAULT_SYSTEM_PROMPT ="""You are a helpful, respectful and honest assistant. Always answer as helpfully as possible. If a question involves biological or chemical domain knowledge, provide professional and accurate analysis."""


GPT_API_KEY =""
GPT_API_URL ="https://api.chatanywhere.tech/v1/chat/completions"
GPT_MODEL_NAME ="gpt-3.5-turbo"

DEVICE =torch .device ("cuda:0"if torch .cuda .is_available ()else "cpu")
BATCH_SIZE =64
CUTOFF_LEN =512
MAX_NEW_TOKENS =128


nltk_data_dir =os .path .expanduser ("~/nltk_data")
nltk .data .path .append (nltk_data_dir )
try :
    nltk .data .find ('tokenizers/punkt')
except LookupError :
    nltk .download ('punkt',download_dir =nltk_data_dir )

scorer =rouge_scorer .RougeScorer (['rougeL'],use_stemmer =True )
smoother =SmoothingFunction ().method4


BERTSCORE_BATCH_SIZE =64


EXTRA_RUNS =[3 ,4 ]
RUN_CONFIGS ={
1 :{"do_sample":False ,"seed":None ,"temperature":None ,"top_p":None },
2 :{"do_sample":True ,"seed":42 ,"temperature":0.3 ,"top_p":0.9 },
3 :{"do_sample":False ,"seed":None ,"temperature":None ,"top_p":None },
4 :{"do_sample":False ,"seed":None ,"temperature":None ,"top_p":None },
}


def run_suffix (run_id ):
    return ""if run_id ==1 else f"_run{run_id }"


def get_run_config (run_id ):
    if run_id not in RUN_CONFIGS :
        raise ValueError (f"Unknown run_id={run_id }, expected one of {list (RUN_CONFIGS )}")
    return RUN_CONFIGS [run_id ]


def decoding_label (run_id ):
    cfg =get_run_config (run_id )
    if not cfg ["do_sample"]:
        return "greedy"
    return f"sample(seed={cfg ['seed']}, temperature={cfg ['temperature']}, top_p={cfg ['top_p']})"


def set_run_seed (run_id ,batch_idx =0 ):

    cfg =get_run_config (run_id )
    if not cfg ["do_sample"]:
        return
    seed =cfg ["seed"]+batch_idx
    torch .manual_seed (seed )
    if torch .cuda .is_available ():
        torch .cuda .manual_seed_all (seed )


def make_generate_kwargs (tokenizer ,run_id ,repetition_penalty =None ):
    cfg =get_run_config (run_id )
    kwargs ={
    "pad_token_id":tokenizer .pad_token_id ,
    "eos_token_id":tokenizer .eos_token_id ,
    }
    if repetition_penalty is not None :
        kwargs ["repetition_penalty"]=repetition_penalty
    if cfg ["do_sample"]:
        kwargs .update ({
        "do_sample":True ,
        "temperature":cfg ["temperature"],
        "top_p":cfg ["top_p"],
        })
    else :
        kwargs ["do_sample"]=False
    return kwargs


def make_local_infer (model ,tokenizer ,run_id ,repetition_penalty =None ,drop_token_type_ids =False ):
    batch_counter =[0 ]

    def infer (batch_prompts ):
        set_run_seed (run_id ,batch_counter [0 ])
        batch_counter [0 ]+=1
        inputs =tokenizer (
        batch_prompts ,
        return_tensors ="pt",
        padding =True ,
        truncation =True ,
        max_length =CUTOFF_LEN ,
        ).to (DEVICE )
        if drop_token_type_ids and "token_type_ids"in inputs :
            del inputs ["token_type_ids"]
        gen_kwargs =make_generate_kwargs (tokenizer ,run_id ,repetition_penalty =repetition_penalty )
        with torch .no_grad ():
            outputs =model .generate (**inputs ,max_new_tokens =MAX_NEW_TOKENS ,**gen_kwargs )
        res =[]
        for j ,out in enumerate (outputs ):
            input_len =len (inputs ["input_ids"][j ])
            decoded =tokenizer .decode (out [input_len :],skip_special_tokens =True )
            res .append (decoded )
        return res

    return infer


def compute_bertscore (all_records ,device =None ):

    cands =[]
    refs =[]
    for r in all_records :
        gen =(r .get ("generated")or "").strip ()
        ref =(r .get ("expected")or "").strip ()
        if not gen :
            gen ="."
        if not ref :
            ref ="."
        cands .append (gen )
        refs .append (ref )
    if not cands :
        return 0.0 ,0.0 ,0.0
    dev =device if device else ("cuda"if torch .cuda .is_available ()else "cpu")
    P ,R ,F1 =bert_score_score (cands ,refs ,lang ="en",verbose =True ,batch_size =BERTSCORE_BATCH_SIZE ,device =dev )
    return P .mean ().item (),R .mean ().item (),F1 .mean ().item ()


def aggressive_cleanup ():
    gc .collect ()
    torch .cuda .empty_cache ()
    time .sleep (5 )
    print ("GPU memory cleanup done.\n")

def normalize_text (text :str )->str :
    if text is None :return ""
    text =text .lower ()
    text =re .sub (r"[^a-z0-9\s]"," ",text )
    text =re .sub (r"\s+"," ",text ).strip ()
    return text

def extract_expected_keywords (text :str ):
    if not text :return []
    parts =[]
    m1 =re .findall (r"The protein probably be able to ([^.]+)\.",text ,flags =re .IGNORECASE )
    m2 =re .findall (r"The protein probably be able to regulate ([^.]+)\.",text ,flags =re .IGNORECASE )
    m3 =re .findall (r"The protein localizes to the ([^.]+)\.",text ,flags =re .IGNORECASE )
    if m1 :parts .extend (m1 )
    if m2 :parts .extend (m2 )
    if m3 :parts .extend (m3 )
    if not parts :
        parts =re .split (r"[;,]",text )
    kws =[]
    for p in parts :
        for s in re .split (r";",p ):
            s2 =s .strip ()
            if s2 :
                s2 =re .sub (r"[\.]+$","",s2 ).strip ()
                if s2 :kws .append (s2 )
    return kws

def build_vocab (data ):
    vocab_set =set ()
    for item in data :
        if item .get ("task")!="function-prediction":continue
        candidates =extract_expected_keywords (item .get ("output",""))
        for c in candidates :
            norm =normalize_text (c )
            if norm :vocab_set .add (norm )
    return sorted (list (vocab_set ))

def extract_with_vocab (text ,vocab ):
    if not text :return []
    text_norm =normalize_text (text )
    found =[]
    for term in vocab :
        if term in text_norm :found .append (term )
    return sorted (found )

def calculate_keyword_metrics (expected_text ,generated_text ,vocab ):
    exp_norm =[]
    candidates =extract_expected_keywords (expected_text )
    for c in candidates :
        cc =normalize_text (c )
        if cc in vocab :exp_norm .append (cc )
    pred_norm =extract_with_vocab (generated_text ,vocab )
    exp_set =set (exp_norm )
    pred_set =set (pred_norm )
    if not exp_set and not pred_set :return 0.0
    if not pred_set :return 0.0
    inter =exp_set &pred_set
    precision =len (inter )/len (pred_set )
    recall =len (inter )/len (exp_set )if exp_set else 0.0
    f1 =2 *precision *recall /(precision +recall )if (precision +recall )else 0.0
    return f1

def build_prompt (instruction ,input_text ):

    if (input_text or "").strip ():
        user_content =f"{instruction }\n\nContext:\n{(input_text or '').strip ()}"
    else :
        user_content =instruction

    return f"[INST] <<SYS>>\n{DEFAULT_SYSTEM_PROMPT }\n<</SYS>>\n\n{user_content } [/INST] "

def clean_output (output_text ,prompt_text =""):
    if prompt_text and output_text .startswith (prompt_text ):
        output_text =output_text [len (prompt_text ):]
    stop_tokens =["<eos>","</s>","###","[PAD]","[/INST]"]
    for token in stop_tokens :
        if token in output_text :output_text =output_text .split (token )[0 ]
    return output_text .strip ()

def save_results (model_name ,records ,avg_metrics ,total_time ,run_id ):
    suffix =run_suffix (run_id )
    detail_path =f"{model_name }_details{suffix }.json"
    summary_path =f"{model_name }_summary{suffix }.txt"
    with open (detail_path ,"w",encoding ="utf-8")as f :
        json .dump (records ,f ,ensure_ascii =False ,indent =2 )
    with open (summary_path ,"w",encoding ="utf-8")as f :
        f .write (
        f"Model: {model_name }\n"
        f"Run: {run_id }\n"
        f"Decoding: {decoding_label (run_id )}\n"
        f"Total Samples: {len (records )}\n"
        f"Total Time: {total_time :.2f} s\n"
        f"Device: {DEVICE }\n"
        +"-"*40 +"\n"
        )
        for k ,v in avg_metrics .items ():
            f .write (f"{k }: {v :.4f}\n")
    print (f"Results saved for {model_name } ({detail_path }, {summary_path })")

def evaluate_batch_logic (prompts ,instructions ,inputs ,expecteds ,vocab ,infer_func ):
    generated_texts =infer_func (prompts )
    batch_records =[]
    for i ,gen_text in enumerate (generated_texts ):
        expected =expecteds [i ]
        gen_clean =clean_output (gen_text ,prompts [i ]).replace ("#","").replace ("##","").strip ()


        try :r_score =scorer .score (expected ,gen_clean )["rougeL"].fmeasure
        except :r_score =0.0


        try :b_score =sentence_bleu ([word_tokenize (expected )],word_tokenize (gen_clean ),smoothing_function =smoother )
        except :b_score =0.0


        f1 =calculate_keyword_metrics (expected ,gen_clean ,vocab )

        batch_records .append ({
        "instruction":instructions [i ],"input":inputs [i ],"expected":expected ,"generated":gen_clean ,
        "metrics":{"ROUGE-L":r_score ,"BLEU":b_score ,"F1":f1 }
        })
    return batch_records

def process_dataset (data ,vocab ,infer_fn ,model_name ,run_id ,batch_size =BATCH_SIZE ):
    start_time =time .time ()
    target_data =[d for d in data if d .get ("task")=="function-prediction"]
    total_items =len (target_data )
    print (f"Total samples for {model_name } (run {run_id }, {decoding_label (run_id )}): {total_items }")
    all_records =[]
    total_batches =(total_items +batch_size -1 )//batch_size
    for i in range (total_batches ):
        batch =target_data [i *batch_size :(i +1 )*batch_size ]
        prompts =[build_prompt (item ['instruction'],item ['input'])for item in batch ]
        instructions =[item ['instruction']for item in batch ]
        inputs =[item ['input']for item in batch ]
        expecteds =[item ['output']for item in batch ]
        batch_res =evaluate_batch_logic (prompts ,instructions ,inputs ,expecteds ,vocab ,infer_fn )
        all_records .extend (batch_res )
        if (i +1 )%5 ==0 :print (f"Processed batch {i +1 }/{total_batches }")


    metric_keys =["ROUGE-L","BLEU","F1"]
    avg_metrics ={k :[]for k in metric_keys }
    for rec in all_records :
        for k in metric_keys :avg_metrics [k ].append (rec ["metrics"][k ])
    final_avgs ={k :np .mean (v )if v else 0.0 for k ,v in avg_metrics .items ()}


    print (f"  Computing BERTScore for {model_name }...")
    try :
        bs_p ,bs_r ,bs_f1 =compute_bertscore (all_records ,device =str (DEVICE ))
        final_avgs ["BERTScore-P"]=bs_p
        final_avgs ["BERTScore-R"]=bs_r
        final_avgs ["BERTScore-F1"]=bs_f1
    except Exception as e :
        print (f"  BERTScore skipped (e.g. network unreachable or roberta-large not cached): {e }")
        final_avgs ["BERTScore-P"]=0.0
        final_avgs ["BERTScore-R"]=0.0
        final_avgs ["BERTScore-F1"]=0.0

    save_results (model_name ,all_records ,final_avgs ,time .time ()-start_time ,run_id )
    print (f"Completed {model_name } run {run_id }")
    for k ,v in final_avgs .items ():print (f"  {k }: {v :.4f}")
    return final_avgs

def run_llama_lora (data ,vocab ,run_id ):
    print (f"\n--- Starting Llama-2-7B + LoRA Evaluation (run {run_id }) ---")
    aggressive_cleanup ()

    tokenizer =LlamaTokenizer .from_pretrained (BASE_MODEL_PATH )
    tokenizer .pad_token =tokenizer .eos_token
    tokenizer .padding_side ="left"

    print ("Loading Base Model...")
    base_model =LlamaForCausalLM .from_pretrained (
    BASE_MODEL_PATH ,
    torch_dtype =torch .float16 ,
    device_map =None
    ).to (DEVICE )

    print ("Loading LoRA Adapter (PeftModel.from_pretrained)...")
    model =PeftModel .from_pretrained (base_model ,LORA_ADAPTER_PATH )
    model =model .to (DEVICE )
    model .eval ()
    model .config .use_cache =False

    infer =make_local_infer (model ,tokenizer ,run_id ,repetition_penalty =1.2 )
    process_dataset (data ,vocab ,infer ,"Llama-2-7b-LoRA",run_id )

    del model
    del base_model
    del tokenizer
    aggressive_cleanup ()

def run_llama_base (data ,vocab ,run_id ):
    print (f"\n--- Starting Llama-2-7B-Base Evaluation (run {run_id }) ---")
    aggressive_cleanup ()

    tokenizer =LlamaTokenizer .from_pretrained (BASE_MODEL_PATH )
    tokenizer .pad_token =tokenizer .eos_token
    tokenizer .padding_side ="left"

    model =LlamaForCausalLM .from_pretrained (
    BASE_MODEL_PATH ,
    torch_dtype =torch .float16 ,
    device_map =None
    ).to (DEVICE )
    model .eval ()

    infer =make_local_infer (model ,tokenizer ,run_id )
    process_dataset (data ,vocab ,infer ,"Llama-2-7b-Base",run_id )
    del model
    del tokenizer
    aggressive_cleanup ()

def run_galactica (data ,vocab ,run_id ):
    print (f"\n--- Starting Galactica-6.7B Evaluation (run {run_id }) ---")
    aggressive_cleanup ()

    tokenizer =AutoTokenizer .from_pretrained (GALACTICA_PATH )
    if tokenizer .pad_token is None :tokenizer .add_special_tokens ({'pad_token':'[PAD]'})
    tokenizer .padding_side ="left"

    model =AutoModelForCausalLM .from_pretrained (
    GALACTICA_PATH ,
    torch_dtype =torch .float16 ,
    device_map =None
    ).to (DEVICE )
    model .resize_token_embeddings (len (tokenizer ))
    model .eval ()

    infer =make_local_infer (model ,tokenizer ,run_id ,repetition_penalty =1.1 ,drop_token_type_ids =True )
    process_dataset (data ,vocab ,infer ,"Galactica-6.7b",run_id )
    del model ,tokenizer
    aggressive_cleanup ()

def run_gpt (data ,vocab ,run_id ):
    print (f"\n--- Starting GPT-3.5 Evaluation (run {run_id }) ---")
    cfg =get_run_config (run_id )

    def infer (batch_prompts ):
        responses =[]
        for prompt in batch_prompts :
            payload ={
            "model":GPT_MODEL_NAME ,
            "messages":[
            {"role":"system","content":"You are a helpful and precise protein biology assistant."},
            {"role":"user","content":prompt },
            ],
            "temperature":cfg ["temperature"]if cfg ["do_sample"]else 0.0 ,
            }
            if cfg ["seed"]is not None :
                payload ["seed"]=cfg ["seed"]
            headers ={"Authorization":f"Bearer {GPT_API_KEY }","Content-Type":"application/json"}
            try :
                time .sleep (1 )
                r =requests .post (GPT_API_URL ,headers =headers ,data =json .dumps (payload ),timeout =60 )
                resp =r .json ()
                if "choices"in resp and resp ["choices"]:
                    responses .append (resp ["choices"][0 ]["message"]["content"].strip ())
                else :
                    responses .append ("")
            except Exception as e :
                print (f"GPT Error: {e }")
                responses .append ("")
        return responses

    process_dataset (data ,vocab ,infer ,"GPT-3.5",run_id ,batch_size =5 )


def main ():
    print (f"Using Logical Device: {DEVICE }")

    if not os .path .exists (TEST_DATA_PATH ):
        print (f"Error: {TEST_DATA_PATH } not found.")
        return

    with open (TEST_DATA_PATH ,"r",encoding ="utf-8")as f :
        full_data =json .load (f )

    print ("Building Keyword Vocabulary from Ground Truth...")
    vocab =build_vocab (full_data )
    print (f"Vocabulary Size: {len (vocab )}")

    for run_id in EXTRA_RUNS :
        print (f"\n========== Run {run_id } | {decoding_label (run_id )} ==========")
        run_llama_lora (full_data ,vocab ,run_id )
        run_llama_base (full_data ,vocab ,run_id )
        run_galactica (full_data ,vocab ,run_id )
        run_gpt (full_data ,vocab ,run_id )

    print (f"\nRuns {EXTRA_RUNS } completed. Run 1 results remain in files without suffix.")

if __name__ =="__main__":
    main ()
