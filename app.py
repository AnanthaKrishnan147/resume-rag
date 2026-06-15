import pdfplumber # this can be used to read pdfs 
import faiss    #this is used to create database , where the dense vectors can be stored . 
import numpy as np      #numerical python for operations 
from sentence_transformers import SentenceTransformer    #this package is what creates embeddings . they can create full block of text or documents 
# in a single vector .  
from openai import OpenAI   
from dotenv import load_dotenv   #returns key - value pairs from .env files  
import os  # for system operations
from google import genai 
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

client = genai.Client(
   api_key = os.getenv("OPEN_AI_API_KEY")
) 

pdf_path = r"D:\resume_rag\a.pdf"

def extract_text(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf :  # with here is a context manager it guarentees that python will autmatically close the file after 
#opened . after the indendation stops the python closes the file 
        for page in pdf.pages:
            page_text = page.extract_text() 
            if page_text :
                text = text + page_text 
        return text 
                
#these are for testing 

#resume_text = extract_text(r"D:\resume_rag\a.pdf")       
#print(resume_text)

text = extract_text(pdf_path)

#def chunk_text(text):
#    chunk_size = 500   # sets the chunk size , ie it takes 500 characters at a time , 
#    chunks = []
#    for i in range (0 , len(text) , chunk_size):    #the loop condition is from 0 till length of text and increamnented by chunk_size at each iteration
#        chunks.append(text [i:i+chunk_size])    #slicing and storing , here for each 500 characters , i chunck is stored into the chunks array
# this ':' is a slicing operator (list[start:end]) which takes the elements from start til (not including) end . 
#    return chunks 

#chunk = chunk_text(text)
#for i in chunk :
#    print("\n",i)

splitter = RecursiveCharacterTextSplitter(chunk_size = 1200 , chunk_overlap = 300)
chunk = splitter.split_text(text)
#rather than splititing based on number of characters , this function splits based on hierarchy 
#this function splits based on newlines , paragraphs , spaces and characters . it has chunk size and chunk overlap .
#that overlap means that amout of chunk is present in both the adjacent chunks .
#first the entire text it tries to fit in one chunk . if it is larger than the chunk size then , 
#it tries to split based on paragaphs , it that chunk is large then it tries to fit based on new line . 
#still large then it tries to split on characters . it also tries to merge two chunks if possible . 

embedding_model = SentenceTransformer("BAAI/bge-base-en-v1.5")       # the model is selected for the sentence transformer 
embedding = embedding_model.encode(chunk)     #here each chunk becomes a vector of long list of numbers . 

# creating the faiss index 
dimension = embedding.shape[1]
index = faiss.IndexFlatL2(dimension)  # this line creates an empty database called "index" .
index.add(
    np.array(embedding , dtype=np.float32)  #this is where the data is actually added to the database . 
)

question = input("Ask a question: ")

query_embedding = embedding_model.encode([question])

k = 3 
distances , indices = index.search(np.array(query_embedding , dtype = np.float32) , k)  # indices determine how much of the top chunks to retrieve 
#distance represents how close the match was mathematically . 

print("\n Retrieved chunks are ")
print("-"*50)

for i,idx in enumerate(indices[0]):  # using enumerate we get the index values in the arra i and actual values in idx
    print(f"chunk{i+1}")
    print(f"index{idx}")
    print(f"distance{distances[0][i]}")
    
    print("\ncontents")
    print(chunk[idx])
    print("\n" + "="*50)

context = ""
for idx in indices[0]:
    context += (chunk[idx] + "\n")
    
prompt = f"""
    Answer only from the resume 
    
    resume context :
    {context}
    
    question :
    {question}
    
    Answer:
"""
response = client.models.generate_content(
    model = "gemini-2.5-flash" ,
    contents = prompt
)

print(response.text)