import subprocess
import re
import json
from sentence_transformers import SentenceTransformer
import weaviate
import weaviate.classes.config as wvc
from weaviate.classes.query import Filter
from datetime import datetime, timezone

# --- Configuration ---
OLLAMA_MODEL = "mistral:7b"
PROFILE_COLLECTION = "AstronautProfile"
LOG_COLLECTION = "ConversationLog"
EMOTIONAL_COLLECTION = "EmotionalContext"

# --- Weaviate Setup ---
client = weaviate.connect_to_local()
print("✅ Weaviate is ready!")

# --- Ensure collections exist ---
for col_name in [PROFILE_COLLECTION, LOG_COLLECTION, EMOTIONAL_COLLECTION]:
    if not client.collections.exists(col_name):
        print(f"Collection '{col_name}' not found. Creating with new schema...")
        client.collections.create(
            name=col_name,
            vectorizer_config=wvc.Configure.Vectorizer.none(),
            properties=[
                wvc.Property(name="content", data_type=wvc.DataType.TEXT),
                wvc.Property(name="role", data_type=wvc.DataType.TEXT),
                wvc.Property(name="creation_date", data_type=wvc.DataType.DATE),
                wvc.Property(name="memory_key", data_type=wvc.DataType.TEXT),
                wvc.Property(name="status", data_type=wvc.DataType.TEXT),
                wvc.Property(name="importance", data_type=wvc.DataType.NUMBER),
            ]
        )
        print(f"✅ Collection '{col_name}' created successfully.")

profile = client.collections.get(PROFILE_COLLECTION)
logs = client.collections.get(LOG_COLLECTION)
emotional = client.collections.get(EMOTIONAL_COLLECTION)

# --- Load Embedding Model ---
print("Loading embedding model...")
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Embedding model loaded.")

def get_embedding(text: str):
    """Generates a vector embedding for a given text string."""
    return embed_model.encode(text).tolist()

# --- Core Memory Functions ---
def add_memory(collection, content, role="fact", memory_key=None, status="active", importance=5):
    """Adds a new memory object to a specified Weaviate collection."""
    collection.data.insert(
        properties={
            "content": content,
            "role": role,
            "creation_date": datetime.now(timezone.utc).isoformat(),
            "memory_key": memory_key,
            "status": status,
            "importance": importance
        },
        vector=get_embedding(content)
    )

def update_memory(collection, memory_key, new_content, importance=5):
    """
    Updates a memory by deprecating the old version and inserting a new one.
    Only updates if the new content is meaningfully different.
    """
    result = collection.query.fetch_objects(
        filters=(Filter.by_property("memory_key").equal(memory_key) & 
                Filter.by_property("status").equal("active")),
        limit=1
    )
    
    if result.objects:
        old_content = result.objects[0].properties.get('content', '')
        
        # Don't update if content is essentially the same
        if old_content.lower().strip() == new_content.lower().strip():
            return False
            
        old_uuid = result.objects[0].uuid
        collection.data.update(uuid=old_uuid, properties={"status": "deprecated"})
        
    add_memory(collection, new_content, role="fact", memory_key=memory_key, importance=importance)
    return True

def get_specific_fact(memory_key):
    """Retrieves a specific fact by its memory key."""
    result = profile.query.fetch_objects(
        filters=(Filter.by_property("memory_key").equal(memory_key) & 
                Filter.by_property("status").equal("active")),
        limit=1
    )
    
    if result.objects:
        return result.objects[0].properties.get('content', '')
    return None

def retrieve_memories(query, top_k=10):
    """
    Performs intelligent memory retrieval with priority on core facts.
    """
    embedding = get_embedding(query)
    
    # Always get core identity facts
    core_facts = []
    for key in ["name", "mission", "family", "home", "role"]:
        fact = get_specific_fact(key)
        if fact:
            core_facts.append({"content": fact, "importance": 10, "type": "core"})
    
    # Get contextually relevant memories
    relevant_objects = []
    for col in [profile, logs, emotional]:
        result = col.query.near_vector(
            near_vector=embedding,
            limit=top_k,
            filters=Filter.by_property("status").equal("active")
        )
        relevant_objects.extend(result.objects)
    
    # Combine and prioritize
    all_memories = core_facts + [
        {
            "content": obj.properties['content'],
            "importance": obj.properties.get('importance', 5),
            "date": obj.properties['creation_date'],
            "type": obj.properties.get('role', 'fact')
        }
        for obj in relevant_objects
    ]
    
    # Sort by importance and recency
    all_memories.sort(
        key=lambda x: (x.get('importance', 5), x.get('date', '')),
        reverse=True
    )
    
    return all_memories[:top_k]

def build_context_for_kai(memories):
    """Builds a natural context summary for Kai to use."""
    core_facts = []
    emotional_notes = []
    recent_topics = []
    
    for mem in memories:
        content = mem['content']
        mem_type = mem.get('type', 'fact')
        
        if mem_type == 'core' or mem.get('importance', 5) >= 8:
            core_facts.append(content)
        elif mem_type == 'emotional':
            emotional_notes.append(content)
        elif mem_type == 'conversation_log':
            recent_topics.append(content)
    
    context = ""
    
    if core_facts:
        context += "CORE FACTS YOU KNOW:\n" + "\n".join(core_facts) + "\n\n"
    
    if emotional_notes:
        context += "EMOTIONAL CONTEXT:\n" + "\n".join(emotional_notes[-3:]) + "\n\n"
    
    if recent_topics:
        context += "RECENT CONVERSATION:\n" + "\n".join(recent_topics[-3:]) + "\n\n"
    
    return context if context else "This is your first conversation with this astronaut."

# --- Ollama Functions ---
def ask_ollama(prompt: str, timeout=120, max_retries=2):
    """Sends a prompt to the Ollama model with retry logic."""
    for attempt in range(max_retries):
        try:
            result = subprocess.run(
                ["ollama", "run", OLLAMA_MODEL],
                input=prompt.encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout
            )
            if result.stderr:
                error_msg = result.stderr.decode().strip()
                if error_msg and "pulling" not in error_msg.lower():
                    print(f"⚠️ Ollama warning: {error_msg}")
            return result.stdout.decode().strip()
        except subprocess.TimeoutExpired:
            if attempt < max_retries - 1:
                print(f"⏳ Response taking longer than expected, retrying... ({attempt + 1}/{max_retries})")
            else:
                print("⚠️ Ollama is taking too long. Using fallback response.")
                return None
        except Exception as e:
            print(f"⚠️ Error communicating with Ollama: {e}")
            return None
    return None

def extract_facts_with_llm(user_input: str, existing_context: str):
    """
    Extracts meaningful facts that should be remembered long-term.
    Uses rule-based fallback if LLM fails.
    """
    # Shortened prompt for faster processing
    fact_extraction_prompt = f"""Extract long-term facts from astronaut message. Reply with JSON only.

Known: {existing_context[:500]}

Message: "{user_input}"

Extract: name, mission details, family, preferences, medical info
Skip: emotions, greetings, questions

JSON format: {{"key": {{"content": "The astronaut's key is value.", "importance": 8}}}}
Return {{}} if nothing new.

JSON:"""

    response = ask_ollama(fact_extraction_prompt, timeout=90)
    
    # Fallback to rule-based extraction if LLM fails
    if response is None:
        return extract_facts_rule_based(user_input, existing_context)
    
    try:
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0]
        elif "```" in response:
            response = response.split("```")[1].split("```")[0]
        
        response = response.strip()
        if not response or response == "{}":
            return {}
            
        facts = json.loads(response)
        return facts if isinstance(facts, dict) else {}
    except Exception as e:
        print(f"⚠️ Fact extraction failed, using rule-based fallback")
        return extract_facts_rule_based(user_input, existing_context)

def extract_facts_rule_based(user_input: str, existing_context: str):
    """Rule-based fact extraction as fallback."""
    facts = {}
    lower_input = user_input.lower()
    
    # Extract name
    name_patterns = [
        r"my name is (\w+)",
        r"i'?m (\w+)",
        r"call me (\w+)",
        r"this is (\w+)"
    ]
    for pattern in name_patterns:
        match = re.search(pattern, lower_input)
        if match and "name" not in existing_context.lower():
            name = match.group(1).capitalize()
            facts["name"] = {
                "content": f"The astronaut's name is {name}.",
                "importance": 10
            }
            break
    
    # Extract mission duration
    if "month" in lower_input or "week" in lower_input or "day" in lower_input:
        if "since" in lower_input or "been here" in lower_input:
            duration_match = re.search(r"(\d+)\s+(month|week|day)s?", lower_input)
            if duration_match:
                facts["mission_duration"] = {
                    "content": f"The astronaut has been in space for {duration_match.group(1)} {duration_match.group(2)}s.",
                    "importance": 7
                }
    
    return facts

def detect_emotional_state(user_input: str):
    """Detects and stores emotional context from the conversation."""
    # Shortened prompt
    emotion_prompt = f"""Analyze emotion briefly. JSON only.

Message: "{user_input}"

Format: {{"emotion": "stressed", "needs_support": true, "context": "brief note"}}

JSON:"""

    response = ask_ollama(emotion_prompt, timeout=60)
    
    # Fallback to rule-based detection
    if response is None:
        return detect_emotion_rule_based(user_input)
    
    try:
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0]
        elif "```" in response:
            response = response.split("```")[1].split("```")[0]
        
        emotion_data = json.loads(response.strip())
        
        if emotion_data.get("needs_support") or emotion_data.get("emotion"):
            emotional_note = f"Astronaut felt {emotion_data.get('emotion', 'uncertain')} - {emotion_data.get('context', 'expressed feelings')}"
            add_memory(emotional, emotional_note, role="emotional", importance=6)
            return emotion_data
        return None
    except:
        return detect_emotion_rule_based(user_input)

def detect_emotion_rule_based(user_input: str):
    """Rule-based emotion detection as fallback."""
    lower_input = user_input.lower()
    
    emotion_keywords = {
        "stressed": ["stressed", "overwhelmed", "pressure", "too much"],
        "lonely": ["lonely", "alone", "isolated", "miss"],
        "worried": ["worried", "anxious", "nervous", "scared"],
        "tired": ["tired", "exhausted", "fatigue", "worn out"],
        "sad": ["sad", "down", "depressed", "unhappy"],
        "excited": ["excited", "thrilled", "amazing", "awesome"]
    }
    
    for emotion, keywords in emotion_keywords.items():
        if any(keyword in lower_input for keyword in keywords):
            needs_support = emotion in ["stressed", "lonely", "worried", "sad", "tired"]
            emotional_note = f"Astronaut felt {emotion} - detected from keywords"
            if needs_support:
                add_memory(emotional, emotional_note, role="emotional", importance=6)
            return {
                "emotion": emotion,
                "needs_support": needs_support,
                "context": f"Expressed feeling {emotion}"
            }
    
    return None

def generate_response(user_input: str, context: str, astronaut_name: str = None, emotion_data: dict = None):
    """
    Generates a warm, human-like response from Kai.
    """
    # Build emotional context if available
    emotion_context = ""
    if emotion_data and emotion_data.get("needs_support"):
        emotion_context = f"\nIMPORTANT: The astronaut is feeling {emotion_data.get('emotion', 'distressed')}. Provide empathetic support."
    
    # Shortened, focused prompt
    system_prompt = f"""You are Kai, a warm AI friend for astronaut {astronaut_name if astronaut_name else 'in space'}.

Personality: Caring friend, natural conversation, use contractions, be genuine.

Memory: {context[:800]}
{emotion_context}

Message: "{user_input}"

Respond naturally (2-4 sentences):"""

    response = ask_ollama(system_prompt, timeout=90)
    
    # Fallback response if LLM fails
    if response is None:
        return generate_fallback_response(user_input, astronaut_name, emotion_data)
    
    return response

def generate_fallback_response(user_input: str, astronaut_name: str = None, emotion_data: dict = None):
    """Generates a simple fallback response when LLM is unavailable."""
    name = astronaut_name if astronaut_name else "friend"
    lower_input = user_input.lower()
    
    # Empathetic responses for emotions
    if emotion_data and emotion_data.get("needs_support"):
        emotion = emotion_data.get("emotion", "stressed")
        responses = {
            "stressed": f"I hear you, {name}. It sounds like things are tough right now. Want to talk about what's on your mind?",
            "lonely": f"I'm here with you, {name}. Being isolated is really hard. What would help you feel more connected right now?",
            "worried": f"I understand you're worried, {name}. It's okay to feel that way. Let's work through this together.",
            "tired": f"You sound exhausted, {name}. Have you been able to get enough rest? Your wellbeing matters.",
            "sad": f"I'm sorry you're feeling down, {name}. I'm here to listen whenever you need me."
        }
        return responses.get(emotion, f"I'm here for you, {name}. Tell me more about how you're feeling.")
    
    # Greeting responses
    if any(word in lower_input for word in ["hello", "hi", "hey"]):
        return f"Hey {name}! Good to hear from you. How are things going up there?"
    
    # Name queries
    if "my name" in lower_input or "what's my name" in lower_input:
        if astronaut_name:
            return f"Your name is {astronaut_name}. Everything alright?"
        return "I don't think you've told me your name yet. What should I call you?"
    
    # Default response
    return f"I'm having a bit of trouble processing right now, {name}, but I'm here and listening. Could you tell me more?"

# --- Enhanced Memory Recall ---
def handle_memory_query(query: str, context: str, astronaut_name: str = None):
    """Handles direct questions about what Kai remembers."""
    # Shortened prompt
    recall_prompt = f"""Answer from memory naturally.

Memory: {context[:600]}

Question: "{query}"

Direct answer:"""

    response = ask_ollama(recall_prompt, timeout=60)
    
    if response is None:
        # Rule-based memory recall
        lower_query = query.lower()
        if "name" in lower_query:
            if astronaut_name:
                return f"Your name is {astronaut_name}. Is everything okay?"
            return "I don't think you've told me your name yet. What should I call you?"
        
        if context:
            return f"Let me check... {context[:200]}... Does that help?"
        return "Hmm, I'm not sure I have that information yet. Want to tell me more?"
    
    return response

# --- Chat Startup ---
print("\n" + "="*60)
print("           KAI - Your Astronaut Companion")
print("="*60)
astronaut_id = input("\nEnter your astronaut ID: ").strip().lower()
print(f"\n✅ Connection established, astronaut.")
print("🤖 Kai is online and ready to chat.")
print("\nType 'quit' to disconnect.\n")
print("-"*60 + "\n")

# Check for existing astronaut profile
astronaut_name = None
name_fact = get_specific_fact("name")
if name_fact:
    match = re.search(r"name is (.+?)[\.]", name_fact)
    if match:
        astronaut_name = match.group(1).strip()
        print(f"Kai: Hey {astronaut_name}! Good to see you again. How are you doing?\n")
else:
    print("Kai: Hey there! I'm Kai. I'm here to keep you company during your mission. What's on your mind?\n")

# --- Main Chat Loop ---
try:
    conversation_count = 0
    
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
            
        if user_input.lower() in ["quit", "exit", "goodbye"]:
            farewell = f"Take care, {astronaut_name}! " if astronaut_name else "Take care! "
            print(f"\nKai: {farewell}I'm here whenever you need me. Stay safe out there. 🚀\n")
            break

        conversation_count += 1
        
        # Retrieve relevant memories with core facts always included
        memories = retrieve_memories(user_input)
        context = build_context_for_kai(memories)
        
        # Check if this is a direct memory question
        is_memory_query = any(phrase in user_input.lower() for phrase in 
                             ["my name", "remember my", "what's my", "who am i", "do you know"])
        
        # Detect emotional state
        emotional_state = detect_emotional_state(user_input)
        if emotional_state and emotional_state.get("needs_support"):
            print("💙 [Kai is listening carefully...]")
        
        # Extract new facts (but be selective)
        try:
            extracted_facts = extract_facts_with_llm(user_input, context)
        except Exception as e:
            print(f"⚠️ Fact extraction error: {e}")
            extracted_facts = {}
        
        if extracted_facts:
            for key, fact_data in extracted_facts.items():
                content = fact_data.get("content", "")
                importance = fact_data.get("importance", 5)
                
                # Only show update message for important facts
                try:
                    if update_memory(profile, key, content, importance) and importance >= 7:
                        print(f"🧠 [Kai made a mental note]")
                except Exception as e:
                    print(f"⚠️ Memory update error: {e}")
                
                # Update name reference
                if key == "name":
                    match = re.search(r"name is (.+?)[\.]", content)
                    if match:
                        astronaut_name = match.group(1).strip()
        
        # Generate response
        try:
            if is_memory_query:
                response = handle_memory_query(user_input, context, astronaut_name)
            else:
                response = generate_response(user_input, context, astronaut_name, emotional_state)
            
            if not response:
                response = generate_fallback_response(user_input, astronaut_name, emotional_state)
                
        except Exception as e:
            print(f"⚠️ Response generation error: {e}")
            response = generate_fallback_response(user_input, astronaut_name, emotional_state)
        
        print(f"Kai: {response}\n")

        # Log conversation
        conv_summary = f"User: {user_input[:100]}... | Kai: {response[:100]}..."
        add_memory(logs, conv_summary, role="conversation_log", importance=3)
        
        # Periodic memory consolidation hint
        if conversation_count % 15 == 0:
            print("💾 [Memory checkpoint saved]\n")

finally:
    client.close()
    print("\n🔌 Connection closed. All memories saved safely.\n")