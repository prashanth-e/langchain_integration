import pyttsx3 
import pdfplumber as pp
import os
from  transformers import pipeline

engine = pyttsx3.init()

def get_book_audio():

    all_data =''
    with pp.open("bejm106.pdf") as pdf:
        for page_no,page in enumerate(pdf.pages,start=1):
            data = page.extract_text()
            all_data += data
    engine.save_to_file(all_data, "output.mp3")
    print("Audio file created successfully: output.mp3")
    engine.runAndWait()
    engine.stop()
# get_book_audio()

def get_book_text():
    all_data = ''
    with pp.open("bejm106.pdf") as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            data = page.extract_text()
            all_data += data
    # with open("output.txt", "w", encoding="utf-8") as file:
    #     file.write(all_data)
    # print("Text file created successfully: output.txt")
    return all_data

book_content = get_book_text() 

# Initialize text summarization pipeline
summarizer = pipeline("summarization")  
summary = summarizer(book_content, max_length=130, min_length=30, do_sample=False)
print("Summary of the book:")   
print(summary[0]['summary_text'])
# get_book_audio()      
