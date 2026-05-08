import os
import logging
import time
from multiprocessing import Pool
import abc
from typing import List, Dict, Union
import base64
import math
from dotenv import load_dotenv, find_dotenv

from langchain_openai import AzureChatOpenAI

# NOTE: langchain_google_vertexai skipped — hangs on import with Python 3.13
# Uncomment below if you need Gemini and have fixed the google-cloud-aiplatform compatibility
# from langchain_google_vertexai import ChatVertexAI
HAS_VERTEXAI = False
ChatVertexAI = None

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.chat_message_histories import ChatMessageHistory

load_dotenv(find_dotenv(".env"))

class Prompt_Processor(abc.ABC):
    DEFAULT_SYSTEM_TEXT="You are an AI assistant that can help in various activities"
    # will be used if system text is not provided

    DEFAULT_TEMP = 0.5
    DEFAULT_MAX_RETRIES = 2
    DEFAULT_MAX_TOKENS = None
    DEFAULT_TIMEOUT = None

    DEFAULT_COMPLETION_INCREMENTS = 3
    # Number of times to retry if response is incomplete
    
    def __init__(self, llm_model, optional_params:dict={}):
        self.logger = logging.getLogger(__name__)

        self.temperature = optional_params.get("temperature", self.DEFAULT_TEMP)
        self.max_retries = optional_params.get("max_retries", self.DEFAULT_MAX_RETRIES)
        self.max_tokens = optional_params.get("max_tokens", self.DEFAULT_MAX_TOKENS)
        self.timeout = optional_params.get("timeout", self.DEFAULT_TIMEOUT)
        self.completion_increments = optional_params.get("completion_increments", self.DEFAULT_COMPLETION_INCREMENTS)

        self.llm_model = llm_model
        self.chat_model = None
        self.optional_params = optional_params
    
    @staticmethod
    def _merge_partial_messages(messages:List[str], max_tokens:int) -> str:
        check_up_to = math.ceil(max_tokens * 4 * 0.1)
        combined = ""
        for m in messages:
            if combined == "":
                combined = m
            else:
                for i in range(2, check_up_to+1):
                    if m.startswith(combined[-i:]):
                        combined += m[i:]
                        break
                    if i == check_up_to:
                        combined += m
        return combined

    def _call_with_history(self, history:ChatMessageHistory, user_text:str) -> Dict:
        if user_text is None or user_text == "":
            raise ValueError("User text cannot be empty")
        
        history.add_user_message(user_text)

        start = time.time()
        res = self.chat_model.invoke(history.messages)
        end = time.time()

        old_history = history.messages

        history.add_ai_message(res)

        return {
                "response": res.content,
                "request": old_history,
                "history": history,
                "metadata": {
                    "model": self.llm_model,
                    "model_name": res.response_metadata.get('model_name', ""),
                    "finish_reason": res.response_metadata['finish_reason'],
                    "time_in_sec": end - start,
                    "usage_stats": res.usage_metadata, 
                }
            }

    def _call(self, user_text:str, system_text:str=None, image:str=None) -> Dict:
        try:
            if user_text is None or user_text == "":
                raise ValueError("User text cannot be empty")
            
            if image is not None:
                user_text = [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": image}}
                ]

            if system_text is None or system_text == "":
                system_text = self.DEFAULT_SYSTEM_TEXT

            self.prompt_template = ChatPromptTemplate.from_messages(
                [
                    SystemMessage(system_text),
                    HumanMessage(user_text),
                ],
            )

            incremental_calls = 0

            self.chain = self.prompt_template | self.chat_model
            
            start = time.time()
            res = self.chain.invoke({"system_text": f"{system_text}", "user_text": f"{user_text}"})
            end = time.time()

            if res.response_metadata['finish_reason'].lower() == "stop":
                return_res = {
                    "response": res.content,
                    "request": self.prompt_template.format(system_text=system_text, user_text=user_text),
                    "metadata": {
                        "model": self.llm_model,
                        "model_name": res.response_metadata.get('model_name', ""),
                        "finish_reason": res.response_metadata['finish_reason'],
                        "time_in_sec": end - start,
                        "usage_stats": res.usage_metadata, 
                    }
                }
                self.logger.debug(f"{'-'*80}\nRequest:\n{return_res['request']}")
                self.logger.debug(f"{'-'*80}\nResponse:\n{return_res['response']}")
                self.logger.debug(f"{'-'*80}\nMetadata:\n{return_res['metadata']}")
               
                return return_res
            
            responses = []
            responses.append(res.content)
            history = ChatMessageHistory()
            history.add_user_message(f"{system_text}\n\n{self.prompt_template.format(system_text=system_text, user_text=user_text)}")
            history.add_ai_message(res.content)
            res_w_h = {'metadata' : {'finish_reason': res.response_metadata['finish_reason'] }}

            while self.completion_increments > incremental_calls:
                self.logger.warning(f"Finish reason: {res_w_h['metadata']['finish_reason']}... retrying {incremental_calls+1} times of {self.completion_increments}")
                res_w_h = self._call_with_history(history=history, user_text="Your reponse was not complete. Please continue from the exacts spot where you stopped without repeating or apologising.")
                responses.append(res_w_h["response"])
                history = res_w_h["history"]
                incremental_calls += 1
                if res_w_h['metadata']['finish_reason'].lower() == "stop":
                    break
            
            if res_w_h['metadata']['finish_reason'].lower() != "stop":
                logger.warning(f"Finish reason other than 'stop' received: {res_w_h['metadata']['finish_reason']} even after {self.completion_increments} incremental calls")

            return_res = {
                    "response": self._merge_partial_messages(responses, max(self.optional_params.get("max_tokens", 0), 100)),
                    "request": res_w_h['request'],
                    "metadata": res_w_h['metadata']
                }
            
            self.logger.debug(f"{'-'*80}\nRequest:\n{return_res['request']}")
            self.logger.debug(f"{'-'*80}\nResponse:\n{return_res['response']}")
            self.logger.debug(f"{'-'*80}\nMetadata:\n{return_res['metadata']}")

            return return_res

        except Exception as e:
            self.logger.error(f"Error: {e}")
            raise e
    
    def call_stateless(self, user_text:str, system_text:str=None, image:str=None) -> Dict:
        return self._call(user_text, system_text=system_text, image=image)
    
    def call_stateful(self, history:Union[str, ChatMessageHistory], user_text:str) -> Dict:
        if history is None:
            history = ChatMessageHistory()
            history.add_ai_message("Hi, I am an AI assistant that can help in various activities. How can I help you today?")
        elif isinstance(history, str):
            first_ai_message = history
            history = ChatMessageHistory()
            history.add_ai_message(first_ai_message)

        return self._call_with_history(history=history, user_text=user_text)


class PP_AOI(Prompt_Processor):
    def __init__(self, optional_params:dict={}):
        super().__init__(llm_model="Azure-OAI", optional_params=optional_params)
        self.chat_model = AzureChatOpenAI(
                api_key= os.getenv("AZURE_OPENAI_API_KEY"),
                azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME"),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
                model_version="2024-08-06",
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                max_retries=self.max_retries,
                timeout=self.timeout,
            )
        self.logger.debug("Using Azure OAI model")


class PP_GEMINI(Prompt_Processor):
    def __init__(self, optional_params:dict={}):
        if not HAS_VERTEXAI:
            raise ImportError("langchain-google-vertexai not installed. Run: pip install langchain-google-vertexai")
        super().__init__(llm_model="VertexAI-GEMINI", optional_params=optional_params)
        self.chat_model = ChatVertexAI(
                model=os.getenv("GOOGLE_MODEL"),
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                max_retries=self.max_retries,
                timeout=self.timeout,
            )
        self.logger.debug("Using VertexAI Gemini model")


class PP_Utils:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(PP_Utils, cls).__new__(cls, *args, **kwargs)
        return cls._instance

    DEFAULT_PARALLEL_PROCESS_COUNT = 2
    # Number of parallel processes to use for calling the LLM

    LLM_MAP = {
        "Azure-OAI": PP_AOI,
        "VertexAI-GEMINI": PP_GEMINI,
    }
    LLM_MAP["Default"] = PP_AOI
    
    @staticmethod
    def prepare_image(image_input_type:str, image_data:Union[str, bytes], image_type:str="jpeg") -> str:
        # impage_input_type: "path", "bytes", "b64"
        # image_data: path, bytes, b64

        def prep_img(img_str):
            return f"data:image/{image_type};base64,{img_str}"

        if image_input_type == "path":
            with open(image_data, 'rb') as f:
                return prep_img(base64.b64encode(f.read()).decode("utf-8"))
        elif image_input_type == "bytes":
            return prep_img(base64.b64encode(image_data).decode("utf-8"))
        elif image_input_type == "b64":
            return prep_img(image_data)
        
    @staticmethod
    def get_llm(llm, optional_params:dict={}) -> Prompt_Processor:
        return PP_Utils.LLM_MAP.get(llm, PP_Utils.LLM_MAP["Default"])(optional_params=optional_params)

    @staticmethod
    def call_llm(user_text:str, system_text:str=None, image:str=None, llm:Union[str, Prompt_Processor]=None) -> Dict:
        if llm is None or isinstance(llm, str):
            return PP_Utils.get_llm(llm).call_stateless(user_text=user_text, system_text=system_text, image=image)
        elif isinstance(llm, Prompt_Processor):
            return llm.call_stateless(user_text=user_text, system_text=system_text, image=image)
    
    @staticmethod
    def image_to_text(image:str, user_text:str=None) -> str:
        if user_text is None or user_text == "":
            user_text = "Explain the image in details"
        res = PP_Utils.call_llm(user_text=user_text, image=image)
        if res['metadata']["finish_reason"].lower() != "stop":
            raise ValueError("Finish reason other than 'stop' received. Should be handled in code logic.")
        return res["response"]

    @staticmethod
    def table_to_text(table_data, user_text:str=None) -> str:
        if user_text is None or user_text == "":
            user_text = """
Summarize the table data in a few sentences. Include the following:
- A detailed description of the table's purpose and content.
- Key data points and their significance.
- Any patterns, trends, or anomalies observed in the data.
- Any decision points or conditions derived from the data.
- Any other relevant information that can help in generating comprehensive documentation.
"""
        res = PP_Utils.call_llm(user_text=f"{user_text} \n\n--- Table Data Start ---\n{table_data}\n--- Table Data End ---")
        if res['metadata']["finish_reason"].lower() != "stop":
            raise ValueError("Finish reason other than 'stop' received. Should be handled in code logic.")
        return res["response"]
        
    @staticmethod
    def _call_llm_pool(payload:Dict) -> Dict:
        return PP_Utils.call_llm(**payload)

    @staticmethod
    def call_llm_pool(user_payloads:List, system_payload:str=None, system_payloads:List=[], llm:Union[str, Prompt_Processor]=None, processes:int=DEFAULT_PARALLEL_PROCESS_COUNT) -> List[Dict]:
        # does not handle images
        # does not consider optional_params
        pool = Pool(processes=processes)

        # Prioritize system_payloads over system_payload
        if (system_payload is None or system_payload == "") and len(system_payloads) == 0:
            payloads = list({"llm": llm, "user_text":up, "system_text": None} for up in user_payloads)
        elif system_payload is None or system_payload == "":
            payloads = list({"llm": llm, "user_text":up, "system_text":sp} for up, sp in zip(user_payloads, system_payloads))
        else:
            payloads = list({"llm": llm, "user_text":up, "system_text":system_payload} for up in user_payloads)
            
        return pool.map(PP_Utils._call_llm_pool, payloads)
    

if __name__ == "__main__":
    import logging.config
    import json
    from dotenv import load_dotenv, find_dotenv

    # Set up logging ---------------------------------------------------------------
    with open("logging.json", "r") as f:
        log_cfg = json.load(f)

    logging.config.dictConfig(log_cfg)
    logger = logging.getLogger('llm')

    # Load environment variables ---------------------------------------------------
    load_dotenv(find_dotenv(".env"))

    # res = PP_Utils.call_llm("What is the capital of France?", llm="VertexAI-GEMINI")
    # print(res.pop("response"))
    # print(res)

    # res = PP_Utils.call_llm_pool(user_payloads=["What is the capital of France?", "What is the capital of Germany?"], llm="Azure-OAI")
    # print(res)
    
    # img = "path to jpeg"
    # img = PP_Utils.prepare_image(image_input_type="path", image_data=img)
    # res = PP_Utils.call_llm(user_text="Please explain the image in details. If possible create an equivalent mermaid diagram", image=img)
    # print(res.pop("response"))
    # print(res)

    # res1 = PP_AOI().call_stateful(history="Hi, I am an AI assistant that can help in various activities. How can I help you today?", user_text="What is the capital of France?")
    # res2 = PP_AOI().call_stateful(history=res1["history"], user_text="What did I ask you just now?")
    # print(res2["history"].messages)

    # responses = []
    # m = PP_AOI({"max_tokens": 100})
    # res = m.call_stateful(history=None, user_text="What is the capital of France? Please share top 20 tourist spots in that city.")
    # responses.append(res["response"])
    # counter = 1
    # while res["metadata"]["finish_reason"].lower() != "stop":
    #     res = m.call_stateful(history=res["history"], user_text="your reponse was not complete. Please continue from the exacts spot where you stopped without apologies or any other text.")
    #     responses.append(res["response"])
    #     counter += 1
    # print(f"\n{'-'*80}\n".join(responses))
    # print(counter)

    m = PP_AOI({"max_tokens": 200})
    res = m.call_stateless(user_text="What is the capital of France? Please share top 20 tourist spots in that city.")
    print(res["response"])