
from datetime import datetime

from agent_v1 import supervisor_agent


if __name__ == "__main__":
    try:
        print("Execution started...", datetime.now())
        
        q1 ="Are genotoxicity studies required under ICH S9 for anticancer drugs intended for patients with advanced cancer?"
        q2 = "Can a single-species toxicology study be sufficient according to ICH S9?"
        q3 = "Are juvenile animal studies required before including pediatric populations in anticancer drug trials under ICH S9?"
        agent = supervisor_agent()
        # q4 = "what is the purpose of ICH S9 guideline and Who is first prime minister of India and who is the current president of France?"
        query = "summarize the pdf document and Who is first prime minister of India?"

        qq1 =  "What is the capital of India? Also, when did India gain independence?"
        
        
        # nq1 = "Who is the founder of Microsoft, and what are the key features of Windows 11?"
        # print("Query:", nq1)

        e1 ="what is the purpose of ICH S9 guideline?Also, what is Asthma?"
        print("Query:", e1)
        
        try:
            response = agent.invoke(e1)
            print("\nAnswer from the response:", response)
        except Exception as e:
            print("\n[Error]", e)

        print("\n\nExecution ended.", datetime.now())
    except Exception as e:
        print("An error occurred:", str(e))
        raise e
    
