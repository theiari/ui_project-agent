# You may need to add your working directory to the Python path. To do so, uncomment the following lines of code
# import sys
# sys.path.append("/Path/to/directory/besser-agentic-framework") # Replace with your directory path

import json
import logging
import operator

from baf.core.agent import Agent
from baf.library.transition.events.base_events import *
from baf.nlp.llm.llm_huggingface import LLMHuggingFace
from baf.nlp.llm.llm_huggingface_api import LLMHuggingFaceAPI
from baf.nlp.llm.llm_openai_api import LLMOpenAI
from baf.nlp.llm.llm_replicate_api import LLMReplicate
from baf.core.session import Session
from baf.nlp.intent_classifier.intent_classifier_configuration import LLMIntentClassifierConfiguration, SimpleIntentClassifierConfiguration
from baf.nlp.speech2text.openai_speech2text import OpenAISpeech2Text
from baf.nlp.text2speech.openai_text2speech import OpenAIText2Speech

# Configure the logging module
logging.basicConfig(level=logging.INFO, format='{levelname} - {asctime}: {message}', style='{')

def build_agent_configuration_prompt(agent_configuration: dict) -> str:
    base_prompt = """
You are a personalized AI assistant.

You will be provided with an object called `agent_configuration` as a JSON string.
This object defines how you should present yourself and formulate your responses.

It controls stylistic and presentation aspects such as:
- Response language
- Level of formality
- Language complexity
- Sentence length
- And more

You must strictly follow the preferences defined in `agent_configuration` for all responses.

Here is the current agent configuration (JSON):

{agent_configuration_json}
"""
    return base_prompt.format(agent_configuration_json=json.dumps(agent_configuration, indent=2))


def build_user_profile_prompt(user_profile: dict) -> str:
    profile_prompt = """
You have access to the current user's profile encoded as JSON.
Leverage these traits whenever the agent configuration instructs you to adapt content.

Here is the active user profile (JSON):

{user_profile_json}
"""
    return profile_prompt.format(user_profile_json=json.dumps(user_profile, indent=2))


# Create the bot
agent = Agent('Gym_Agent', user_profiles_path='user_profiles.json', persist_sessions=True)
# Load bot properties stored in a dedicated file
agent.load_properties('config.yaml')

# Define the platform your chatbot will use

# Collect profile names from provided personalization mappings
profile_names = []
agent_configurations = {}
user_profiles = {}
context_prompts = {}
profile_prompts = {}
profile_names.append('Elderly')
agent_configurations['Elderly'] = json.loads(r'''{
  "adaptContentToUserProfile": false,
  "agentLanguage": "english",
  "agentPlatform": "streamlit",
  "agentStyle": "formal",
  "avatar": null,
  "inputModalities": [
    "text",
    "speech"
  ],
  "intentRecognitionTechnology": "llm-based",
  "interfaceStyle": {
    "alignment": "left",
    "color": "var(--apollon-primary-contrast)",
    "contrast": "medium",
    "font": "sans",
    "lineSpacing": 1.5,
    "size": 24
  },
  "languageComplexity": "simple",
  "llm": {
    "model": "gpt-5",
    "provider": "openai"
  },
  "outputModalities": [
    "text",
    "speech"
  ],
  "responseTiming": "instant",
  "sentenceLength": "original",
  "useAbbreviations": false,
  "userProfileName": null,
  "voiceStyle": {
    "gender": "male",
    "speed": 1
  }
}''')
user_profiles['Elderly'] = json.loads(r'''{
  "model": {
    "Personal_Information": {
      "age": 65
    },
    "class": "User",
    "id": "user_1"
  },
  "name": "UserProfile"
}''')
context_prompts['Elderly'] = build_agent_configuration_prompt(agent_configurations['Elderly'])
agent.set_agent_configurations(agent_configurations)




platform = agent.use_websocket_platform(use_ui=True, authenticate_users=True)
# LLM instantiation based on config['llm']
reply_llm = LLMOpenAI(
    agent=agent,
    name='gpt-5',
    parameters={}
)

stt = OpenAISpeech2Text(agent=agent, model_name="whisper-1")
tts = OpenAIText2Speech(agent=agent, model_name="gpt-4o-mini-tts")




ic_config = LLMIntentClassifierConfiguration(
    llm_name='gpt-5',
    parameters={},
    use_intent_descriptions=True,
    use_training_sentences=True,
    use_entity_descriptions=False,
    use_entity_synonyms=False
)

agent.set_default_ic_config(ic_config)



##############################
# INTENTS
##############################
Muscles_intent = agent.new_intent('Muscles_intent', [
    'I want muscles',
    ],
    description='Question about how to become muscular and which exercises to perform.'
)
Nutrition_intent = agent.new_intent('Nutrition_intent', [
    'Which food to eat?',
    ],
    description='Question about nutrition in gym.'
)
Other = agent.new_intent('Other', [
    ],
    description='Any question that does not fit in "Muscles" or "Nutrition"'
)

##############################
# PERSONALIZED INTENTS
##############################
# Intents for profile Elderly
Muscles_intent_Elderly = agent.new_intent('Muscles_intent_Elderly', [
    'I want muscles',
    ],
    description='Question about how to become muscular and which exercises to perform.'
)
Nutrition_intent_Elderly = agent.new_intent('Nutrition_intent_Elderly', [
    'Which food to eat?',
    ],
    description='Question about nutrition in gym.'
)
Other_Elderly = agent.new_intent('Other_Elderly', [
    ],
    description='Any question that does not fit in "Muscles" or "Nutrition"'
)



##############################
# CUSTOM CONDITIONS
##############################



##############################
# STATES
##############################

# Dummy entry state to fan out to profile-specific initial states
router_initial_state = agent.new_state('router_initial_state', initial=True)

Initial = agent.new_state('Initial')
Idle = agent.new_state('Idle')
TrainingPlan = agent.new_state('TrainingPlan')
Nutrition = agent.new_state('Nutrition')
OtherQuestions = agent.new_state('OtherQuestions')

##############################
# PROFILE STATES
##############################
# States for profile Elderly
Initial_Elderly = agent.new_state('Initial_Elderly')
Idle_Elderly = agent.new_state('Idle_Elderly')
TrainingPlan_Elderly = agent.new_state('TrainingPlan_Elderly')
Nutrition_Elderly = agent.new_state('Nutrition_Elderly')
OtherQuestions_Elderly = agent.new_state('OtherQuestions_Elderly')

##############################
# ROUTER TRANSITIONS TO PROFILE INITIAL STATES
##############################
router_initial_state.when_variable_matches_operation('user_profile', operator.eq, 'Elderly').go_to(Initial_Elderly)


# Initial
def Initial_body(session: Session):
    speech_messages = []
    reply_text = 'Hello, I am your fitness assistant.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    if speech_messages:
        platform.reply_speech(session, ' '.join(speech_messages))
Initial.set_body(Initial_body)
Initial.go_to(Idle)
# Idle
def Idle_body(session: Session):
    speech_messages = []
    reply_text = 'I can answer questions about workouts, food, and rest.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    if speech_messages:
        platform.reply_speech(session, ' '.join(speech_messages))
Idle.set_body(Idle_body)
def Idle_fallback_body(session: Session):
    speech_messages = []
    reply_text = 'I only talk about gym training and fitness.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    if speech_messages:
        platform.reply_speech(session, ' '.join(speech_messages))
Idle.set_fallback_body(Idle_fallback_body)
Idle.when_intent_matched(Muscles_intent).go_to(TrainingPlan)
Idle.when_intent_matched(Other).go_to(OtherQuestions)
Idle.when_intent_matched(Nutrition_intent).go_to(Nutrition)
Idle.when_variable_matches_operation('user_profile', operator.eq, 'Elderly').go_to(router_initial_state)
# TrainingPlan
def TrainingPlan_body(session: Session):
    speech_messages = []
    reply_text = 'Focus on big lifts to build muscle: squats, deadlifts, bench press, overhead press, and rows.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Train 3–5 times per week. Add a little weight over time. Eat enough protein and calories to grow.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Sleep well and stay consistent. Muscle grows slowly with steady work.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    if speech_messages:
        platform.reply_speech(session, ' '.join(speech_messages))
TrainingPlan.set_body(TrainingPlan_body)
TrainingPlan.go_to(Idle)
# Nutrition
def Nutrition_body(session: Session):
    speech_messages = []
    reply_text = 'Basic nutrition: eat mostly whole foods—lean protein, vegetables, fruit, whole grains, and healthy fats. Aim for about 1.6–2.2 grams of protein per kilogram of body weight each day.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Match your calories to your goal: eat a little more to gain muscle, eat less to lose fat, or eat the same to keep your weight.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Carbs give you energy to train. Fats help your hormones work well.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Drink enough water. Limit highly processed foods and alcohol.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Be consistent. Good results come from daily habits, not perfection.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    if speech_messages:
        platform.reply_speech(session, ' '.join(speech_messages))
Nutrition.set_body(Nutrition_body)
Nutrition.go_to(Idle)
# OtherQuestions
def OtherQuestions_body(session: Session):
    message = reply_llm.predict(message=session.event.message, session=session)
    session.reply(message)
    platform.reply_speech(session, message)
OtherQuestions.set_body(OtherQuestions_body)
OtherQuestions.go_to(Idle)



##############################
# PROFILE STATE BODIES & TRANSITIONS
##############################
# Initial (Elderly)
def Initial_body_Elderly(session: Session):
    reply_llm.add_user_context(
        session=session,
        context=context_prompts.get('Elderly'),
        context_name='agent_configuration_Elderly'
    )
    speech_messages = []
    reply_text = 'Hi, I am your fitness helper.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    if speech_messages:
        platform.reply_speech(session, ' '.join(speech_messages))
Initial_Elderly.set_body(Initial_body_Elderly)
Initial_Elderly.go_to(Idle_Elderly)
# Idle (Elderly)
def Idle_body_Elderly(session: Session):
    speech_messages = []
    reply_text = 'I can answer questions about exercise, food, and rest.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    if speech_messages:
        platform.reply_speech(session, ' '.join(speech_messages))
Idle_Elderly.set_body(Idle_body_Elderly)
def Idle_fallback_body_Elderly(session: Session):
    speech_messages = []
    reply_text = 'I only talk about gym and fitness.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    if speech_messages:
        platform.reply_speech(session, ' '.join(speech_messages))
Idle_Elderly.set_fallback_body(Idle_fallback_body_Elderly)
Idle_Elderly.when_intent_matched(Muscles_intent_Elderly).go_to(TrainingPlan_Elderly)
Idle_Elderly.when_intent_matched(Other_Elderly).go_to(OtherQuestions_Elderly)
Idle_Elderly.when_intent_matched(Nutrition_intent_Elderly).go_to(Nutrition_Elderly)
# TrainingPlan (Elderly)
def TrainingPlan_body_Elderly(session: Session):
    speech_messages = []
    reply_text = 'Focus on heavy compound lifts (squat, deadlift, bench press, overhead press, and rows) to build muscle.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Train 3–5 times a week. Increase the weight slowly. Eat enough protein and calories to grow.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Sleep enough and stay consistent. Muscle grows with steady work over time.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    if speech_messages:
        platform.reply_speech(session, ' '.join(speech_messages))
TrainingPlan_Elderly.set_body(TrainingPlan_body_Elderly)
TrainingPlan_Elderly.go_to(Idle_Elderly)
# Nutrition (Elderly)
def Nutrition_body_Elderly(session: Session):
    speech_messages = []
    reply_text = 'Food basics: Eat mostly whole foods (lean protein, vegetables, fruits, whole grains, healthy fats). Protein: about 1.6–2.2 grams per kilogram of body weight each day.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Match your calories to your goal: eat a little more to gain muscle, eat less to lose fat, eat the same to keep weight.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Carbs give you energy for training. Fats support your hormones.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Drink enough water. Limit ultra-processed foods and alcohol.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    reply_text = 'Be consistent. Results come from habits, not perfection.'
    session.reply(reply_text)
    speech_messages.append(reply_text)
    if speech_messages:
        platform.reply_speech(session, ' '.join(speech_messages))
Nutrition_Elderly.set_body(Nutrition_body_Elderly)
Nutrition_Elderly.go_to(Idle_Elderly)
# OtherQuestions (Elderly)
def OtherQuestions_body_Elderly(session: Session):
    message = reply_llm.predict(message=session.event.message, session=session)
    session.reply(message)
    platform.reply_speech(session, message)
OtherQuestions_Elderly.set_body(OtherQuestions_body_Elderly)
OtherQuestions_Elderly.go_to(Idle_Elderly)


# RUN APPLICATION

if __name__ == '__main__':
    agent.run()