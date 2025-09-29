"""
TeachSecure-CTI: Adaptive Cybersecurity Curriculum Generation Framework
Complete Python Implementation

This implementation provides a comprehensive framework for generating
adaptive cybersecurity curricula using real-time threat intelligence
and AI-powered personalization.
"""

import numpy as np
import pandas as pd
import json
import requests
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import pickle
import sqlite3
from pathlib import Path
import hashlib
import re
from collections import defaultdict, deque
import threading
import queue
import yaml

# Deep Learning and ML Libraries
try:
    import torch
    import torch.nn as torch_nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available. Using numpy-based implementations.")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Natural Language Processing
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag
from nltk.chunk import ne_chunk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# =============================================================================
# Data Structures and Models
# =============================================================================

@dataclass
class ThreatIntelligence:
    """Represents a threat intelligence item"""
    threat_id: str
    title: str
    description: str
    attack_pattern: str
    severity: float
    timestamp: datetime
    source: str
    mitre_tactics: List[str] = field(default_factory=list)
    mitre_techniques: List[str] = field(default_factory=list)
    indicators: List[str] = field(default_factory=list)
    confidence: float = 0.8
    
@dataclass
class LearnerProfile:
    """Represents a learner's profile and state"""
    learner_id: str
    name: str
    experience_level: str  # 'novice', 'intermediate', 'advanced', 'professional'
    learning_style: Dict[str, float]
    competencies: Dict[str, float]
    preferences: Dict[str, Any]
    performance_history: List[Dict] = field(default_factory=list)
    current_state: np.ndarray = field(default_factory=lambda: np.zeros(10))
    last_updated: datetime = field(default_factory=datetime.now)

@dataclass
class EducationalContent:
    """Represents educational content module"""
    content_id: str
    title: str
    description: str
    content_type: str  # 'concept', 'exercise', 'simulation', 'assessment'
    difficulty_level: float
    prerequisites: List[str]
    learning_objectives: List[str]
    threat_relevance: float
    estimated_duration: int  # minutes
    content_body: str
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class CurriculumModule:
    """Represents a curriculum module"""
    module_id: str
    title: str
    description: str
    content_items: List[EducationalContent]
    threat_intelligence: List[ThreatIntelligence]
    learning_path: List[str]
    assessment_criteria: Dict[str, float]
    personalization_factors: Dict[str, float]

# =============================================================================
# Threat Intelligence Processing Layer
# =============================================================================

class ThreatIntelligenceSource(ABC):
    """Abstract base class for threat intelligence sources"""
    
    @abstractmethod
    def fetch_threats(self, since: datetime = None) -> List[ThreatIntelligence]:
        """Fetch threat intelligence from source"""
        pass

class MITREATTACKSource(ThreatIntelligenceSource):
    """MITRE ATT&CK framework threat intelligence source"""
    
    def __init__(self):
        self.base_url = "https://attack.mitre.org/api/v2"
        self.tactics = [
            "initial-access", "execution", "persistence", "privilege-escalation",
            "defense-evasion", "credential-access", "discovery", "lateral-movement",
            "collection", "command-and-control", "exfiltration", "impact"
        ]
    
    def fetch_threats(self, since: datetime = None) -> List[ThreatIntelligence]:
        """Fetch threats from MITRE ATT&CK"""
        threats = []
        
        # Simulate MITRE ATT&CK data (in real implementation, use actual API)
        sample_threats = [
            {
                "id": "T1566.001",
                "title": "Spearphishing Attachment",
                "description": "Adversaries may send spearphishing emails with malicious attachments",
                "tactic": "initial-access",
                "technique": "phishing",
                "severity": 0.8
            },
            {
                "id": "T1055",
                "title": "Process Injection",
                "description": "Adversaries may inject code into processes",
                "tactic": "privilege-escalation",
                "technique": "process-injection",
                "severity": 0.9
            },
            {
                "id": "T1083",
                "title": "File and Directory Discovery",
                "description": "Adversaries may enumerate files and directories",
                "tactic": "discovery",
                "technique": "file-discovery",
                "severity": 0.6
            }
        ]
        
        for threat_data in sample_threats:
            threat = ThreatIntelligence(
                threat_id=threat_data["id"],
                title=threat_data["title"],
                description=threat_data["description"],
                attack_pattern=threat_data["technique"],
                severity=threat_data["severity"],
                timestamp=datetime.now(),
                source="MITRE ATT&CK",
                mitre_tactics=[threat_data["tactic"]],
                mitre_techniques=[threat_data["technique"]]
            )
            threats.append(threat)
        
        return threats

class CISAKEVSource(ThreatIntelligenceSource):
    """CISA Known Exploited Vulnerabilities source"""
    
    def fetch_threats(self, since: datetime = None) -> List[ThreatIntelligence]:
        """Fetch threats from CISA KEV"""
        threats = []
        
        # Simulate CISA KEV data
        sample_vulnerabilities = [
            {
                "cve": "CVE-2024-1234",
                "vendor": "Microsoft",
                "product": "Windows",
                "description": "Remote code execution vulnerability",
                "severity": 0.95
            },
            {
                "cve": "CVE-2024-5678",
                "vendor": "Apache",
                "product": "Log4j",
                "description": "Remote code execution in logging library",
                "severity": 0.98
            }
        ]
        
        for vuln in sample_vulnerabilities:
            threat = ThreatIntelligence(
                threat_id=vuln["cve"],
                title=f"{vuln['vendor']} {vuln['product']} Vulnerability",
                description=vuln["description"],
                attack_pattern="vulnerability-exploitation",
                severity=vuln["severity"],
                timestamp=datetime.now(),
                source="CISA KEV",
                indicators=[vuln["cve"]]
            )
            threats.append(threat)
        
        return threats

class ThreatIntelligenceAggregator:
    """Aggregates threat intelligence from multiple sources"""
    
    def __init__(self):
        self.sources = []
        self.threat_cache = []
        self.last_update = None
        
    def add_source(self, source: ThreatIntelligenceSource):
        """Add a threat intelligence source"""
        self.sources.append(source)
    
    def aggregate_threats(self, since: datetime = None) -> List[ThreatIntelligence]:
        """Aggregate threats from all sources"""
        all_threats = []
        
        for source in self.sources:
            try:
                threats = source.fetch_threats(since)
                all_threats.extend(threats)
                logger.info(f"Fetched {len(threats)} threats from {source.__class__.__name__}")
            except Exception as e:
                logger.error(f"Error fetching from {source.__class__.__name__}: {e}")
        
        # Remove duplicates and sort by severity
        unique_threats = self._deduplicate_threats(all_threats)
        sorted_threats = sorted(unique_threats, key=lambda t: t.severity, reverse=True)
        
        self.threat_cache = sorted_threats
        self.last_update = datetime.now()
        
        return sorted_threats
    
    def _deduplicate_threats(self, threats: List[ThreatIntelligence]) -> List[ThreatIntelligence]:
        """Remove duplicate threats based on content similarity"""
        if not threats:
            return []
        
        unique_threats = []
        seen_hashes = set()
        
        for threat in threats:
            # Create hash based on title and description
            content_hash = hashlib.md5(
                (threat.title + threat.description).encode()
            ).hexdigest()
            
            if content_hash not in seen_hashes:
                unique_threats.append(threat)
                seen_hashes.add(content_hash)
        
        return unique_threats
    
    def compute_threat_vector(self, threats: List[ThreatIntelligence]) -> np.ndarray:
        """Compute aggregated threat vector as described in Equation (1)"""
        if not threats:
            return np.zeros(100)  # Default embedding size
        
        # Simulate threat embeddings (in real implementation, use actual embeddings)
        embeddings = []
        weights = []
        
        for threat in threats:
            # Simulate embedding based on threat characteristics
            embedding = np.random.normal(0, 1, 100)
            
            # Weight based on severity and recency
            recency_weight = max(0.1, 1.0 - (datetime.now() - threat.timestamp).days / 30.0)
            weight = threat.severity * recency_weight * threat.confidence
            
            embeddings.append(embedding)
            weights.append(weight)
        
        # Compute weighted average as per Equation (1)
        embeddings = np.array(embeddings)
        weights = np.array(weights)
        
        if weights.sum() == 0:
            return embeddings.mean(axis=0)
        
        weighted_sum = np.sum(embeddings * weights.reshape(-1, 1), axis=0)
        return weighted_sum / weights.sum()

# =============================================================================
# Natural Language Processing Layer
# =============================================================================

class ThreatConceptExtractor:
    """Extracts cybersecurity concepts from threat intelligence"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.cybersecurity_keywords = {
            'malware', 'ransomware', 'phishing', 'vulnerability', 'exploit',
            'attack', 'threat', 'breach', 'intrusion', 'backdoor', 'trojan',
            'virus', 'worm', 'spyware', 'botnet', 'ddos', 'injection',
            'authentication', 'authorization', 'encryption', 'firewall'
        }
        
    def extract_concepts(self, threat: ThreatIntelligence) -> Dict[str, float]:
        """Extract educational concepts from threat intelligence"""
        text = threat.title + " " + threat.description
        concepts = {}
        
        # Tokenize and clean text
        tokens = word_tokenize(text.lower())
        tokens = [token for token in tokens if token.isalpha() and 
                 token not in self.stop_words]
        
        # Extract cybersecurity terms
        for token in tokens:
            lemmatized = self.lemmatizer.lemmatize(token)
            if lemmatized in self.cybersecurity_keywords:
                concepts[lemmatized] = concepts.get(lemmatized, 0) + 1
        
        # Named entity recognition for technical terms
        pos_tags = pos_tag(tokens)
        chunks = ne_chunk(pos_tags)
        
        # Extract proper nouns (often technical terms)
        for chunk in chunks:
            if hasattr(chunk, 'label'):
                entity = ' '.join([token for token, pos in chunk.leaves()])
                if len(entity) > 2:  # Filter out short entities
                    concepts[entity] = concepts.get(entity, 0) + 0.5
        
        # Normalize concept scores
        if concepts:
            max_score = max(concepts.values())
            concepts = {k: v/max_score for k, v in concepts.items()}
        
        return concepts
    
    def compute_educational_value(self, concept: str, threat: ThreatIntelligence) -> float:
        """Compute educational value score as per Equation (2)"""
        # Novelty: how recent/new is this concept
        novelty = min(1.0, (datetime.now() - threat.timestamp).days / 30.0)
        
        # Complexity: based on concept characteristics
        complexity = min(1.0, len(concept.split()) * 0.2 + threat.severity * 0.5)
        
        # Relevance: based on threat severity and source reliability
        source_reliability = {"MITRE ATT&CK": 0.9, "CISA KEV": 0.95}.get(threat.source, 0.7)
        relevance = threat.severity * source_reliability
        
        # Weighted combination (alpha=0.3, beta=0.4, gamma=0.3)
        educational_value = 0.3 * novelty + 0.4 * complexity + 0.3 * relevance
        
        return min(1.0, educational_value)

class ContentGenerator:
    """Generates educational content from threat intelligence"""
    
    def __init__(self):
        self.concept_extractor = ThreatConceptExtractor()
        self.content_templates = self._load_content_templates()
    
    def _load_content_templates(self) -> Dict[str, str]:
        """Load content generation templates"""
        return {
            "concept": """
# {title}

## Overview
{description}

## Key Characteristics
{characteristics}

## Detection Methods
{detection_methods}

## Prevention Strategies
{prevention_strategies}

## Real-world Examples
{examples}
""",
            "exercise": """
# Hands-on Exercise: {title}

## Objective
Identify and analyze {threat_type} attacks using the techniques described.

## Scenario
{scenario}

## Tasks
{tasks}

## Expected Outcomes
{outcomes}
""",
            "assessment": """
# Assessment: {title}

## Questions
{questions}

## Practical Component
{practical_component}

## Evaluation Criteria
{evaluation_criteria}
"""
        }
    
    def generate_content(self, threat: ThreatIntelligence, 
                        content_type: str = "concept") -> EducationalContent:
        """Generate educational content from threat intelligence"""
        concepts = self.concept_extractor.extract_concepts(threat)
        
        # Generate content based on template
        template = self.content_templates.get(content_type, self.content_templates["concept"])
        
        content_body = template.format(
            title=threat.title,
            description=threat.description,
            threat_type=threat.attack_pattern,
            characteristics=self._generate_characteristics(threat),
            detection_methods=self._generate_detection_methods(threat),
            prevention_strategies=self._generate_prevention_strategies(threat),
            examples=self._generate_examples(threat),
            scenario=self._generate_scenario(threat),
            tasks=self._generate_tasks(threat),
            outcomes=self._generate_outcomes(threat),
            questions=self._generate_questions(threat),
            practical_component=self._generate_practical_component(threat),
            evaluation_criteria=self._generate_evaluation_criteria(threat)
        )
        
        # Calculate difficulty level
        difficulty_level = self._calculate_difficulty(threat, concepts)
        
        content = EducationalContent(
            content_id=f"content_{threat.threat_id}_{content_type}",
            title=f"{content_type.title()}: {threat.title}",
            description=f"Learn about {threat.title} and related cybersecurity concepts",
            content_type=content_type,
            difficulty_level=difficulty_level,
            prerequisites=self._determine_prerequisites(threat),
            learning_objectives=self._generate_learning_objectives(threat),
            threat_relevance=threat.severity,
            estimated_duration=self._estimate_duration(content_type, difficulty_level),
            content_body=content_body,
            metadata={
                "threat_id": threat.threat_id,
                "mitre_tactics": threat.mitre_tactics,
                "concepts": concepts,
                "generation_timestamp": datetime.now().isoformat()
            }
        )
        
        return content
    
    def _generate_characteristics(self, threat: ThreatIntelligence) -> str:
        """Generate threat characteristics section"""
        characteristics = []
        characteristics.append(f"- Severity Level: {threat.severity:.1f}/1.0")
        characteristics.append(f"- Attack Pattern: {threat.attack_pattern}")
        if threat.mitre_tactics:
            characteristics.append(f"- MITRE Tactics: {', '.join(threat.mitre_tactics)}")
        if threat.indicators:
            characteristics.append(f"- Key Indicators: {', '.join(threat.indicators[:3])}")
        return "\n".join(characteristics)
    
    def _generate_detection_methods(self, threat: ThreatIntelligence) -> str:
        """Generate detection methods based on threat type"""
        methods = {
            "phishing": ["Email filtering", "User training", "URL analysis"],
            "malware": ["Antivirus scanning", "Behavioral analysis", "Network monitoring"],
            "vulnerability-exploitation": ["Vulnerability scanning", "Patch management", "IDS/IPS"],
            "process-injection": ["Process monitoring", "Memory analysis", "EDR solutions"]
        }
        
        detection_list = methods.get(threat.attack_pattern, ["Network monitoring", "Log analysis", "Behavioral detection"])
        return "\n".join([f"- {method}" for method in detection_list])
    
    def _generate_prevention_strategies(self, threat: ThreatIntelligence) -> str:
        """Generate prevention strategies"""
        strategies = [
            "Implement defense-in-depth security architecture",
            "Regular security awareness training",
            "Keep systems updated with latest patches",
            "Deploy advanced threat detection tools",
            "Conduct regular security assessments"
        ]
        return "\n".join([f"- {strategy}" for strategy in strategies])
    
    def _generate_examples(self, threat: ThreatIntelligence) -> str:
        """Generate real-world examples"""
        examples = [
            f"Recent campaigns targeting {threat.attack_pattern} vulnerabilities",
            "Industry-specific attack scenarios",
            "Case studies from security incident reports"
        ]
        return "\n".join([f"- {example}" for example in examples])
    
    def _generate_scenario(self, threat: ThreatIntelligence) -> str:
        """Generate exercise scenario"""
        return f"You are a security analyst investigating a potential {threat.attack_pattern} attack in your organization's network."
    
    def _generate_tasks(self, threat: ThreatIntelligence) -> str:
        """Generate exercise tasks"""
        tasks = [
            f"1. Identify indicators of {threat.attack_pattern} activity",
            "2. Analyze the attack timeline and impact",
            "3. Recommend mitigation strategies",
            "4. Document findings and lessons learned"
        ]
        return "\n".join(tasks)
    
    def _generate_outcomes(self, threat: ThreatIntelligence) -> str:
        """Generate expected learning outcomes"""
        return f"Students will be able to recognize, analyze, and respond to {threat.attack_pattern} attacks effectively."
    
    def _generate_questions(self, threat: ThreatIntelligence) -> str:
        """Generate assessment questions"""
        questions = [
            f"1. What are the key characteristics of {threat.attack_pattern} attacks?",
            "2. How would you detect this type of threat in a network environment?",
            "3. What prevention measures would you recommend?",
            "4. Describe the potential impact on an organization."
        ]
        return "\n".join(questions)
    
    def _generate_practical_component(self, threat: ThreatIntelligence) -> str:
        """Generate practical assessment component"""
        return f"Configure detection rules for {threat.attack_pattern} using provided tools and validate effectiveness."
    
    def _generate_evaluation_criteria(self, threat: ThreatIntelligence) -> str:
        """Generate evaluation criteria"""
        criteria = [
            "Accuracy of threat identification (30%)",
            "Quality of analysis and reasoning (30%)",
            "Effectiveness of proposed solutions (25%)",
            "Clarity of documentation (15%)"
        ]
        return "\n".join([f"- {criterion}" for criterion in criteria])
    
    def _calculate_difficulty(self, threat: ThreatIntelligence, concepts: Dict[str, float]) -> float:
        """Calculate content difficulty level"""
        # Base difficulty on threat severity and concept complexity
        base_difficulty = threat.severity
        concept_complexity = sum(concepts.values()) / max(len(concepts), 1)
        
        # Adjust based on MITRE tactic complexity
        tactic_complexity = {
            "initial-access": 0.3,
            "execution": 0.5,
            "persistence": 0.6,
            "privilege-escalation": 0.7,
            "defense-evasion": 0.8,
            "credential-access": 0.6,
            "discovery": 0.4,
            "lateral-movement": 0.7,
            "collection": 0.5,
            "command-and-control": 0.6,
            "exfiltration": 0.7,
            "impact": 0.8
        }
        
        avg_tactic_complexity = np.mean([tactic_complexity.get(tactic, 0.5) 
                                       for tactic in threat.mitre_tactics])
        
        difficulty = (base_difficulty + concept_complexity + avg_tactic_complexity) / 3.0
        return min(1.0, difficulty)
    
    def _determine_prerequisites(self, threat: ThreatIntelligence) -> List[str]:
        """Determine content prerequisites"""
        prerequisites = ["Basic cybersecurity concepts"]
        
        if threat.severity > 0.7:
            prerequisites.append("Network security fundamentals")
        
        if "privilege-escalation" in threat.mitre_tactics:
            prerequisites.append("Operating system security")
        
        if "command-and-control" in threat.mitre_tactics:
            prerequisites.append("Network protocols and analysis")
        
        return prerequisites
    
    def _generate_learning_objectives(self, threat: ThreatIntelligence) -> List[str]:
        """Generate learning objectives"""
        objectives = [
            f"Understand the characteristics of {threat.attack_pattern} attacks",
            f"Identify indicators of {threat.attack_pattern} activity",
            "Analyze threat impact and risk assessment",
            "Develop appropriate response strategies"
        ]
        return objectives
    
    def _estimate_duration(self, content_type: str, difficulty_level: float) -> int:
        """Estimate content duration in minutes"""
        base_durations = {
            "concept": 30,
            "exercise": 45,
            "simulation": 60,
            "assessment": 30
        }
        
        base_duration = base_durations.get(content_type, 30)
        difficulty_multiplier = 1 + (difficulty_level * 0.5)
        
        return int(base_duration * difficulty_multiplier)

# =============================================================================
# Adaptive Learning Engine
# =============================================================================

class StudentModel:
    """Models student learning state and preferences"""
    
    def __init__(self, learner_id: str):
        self.learner_id = learner_id
        self.state_vector = np.random.normal(0, 0.1, 50)  # 50-dimensional state
        self.competencies = defaultdict(float)
        self.learning_style = {
            "visual": 0.5,
            "auditory": 0.3,
            "kinesthetic": 0.2,
            "reading": 0.4
        }
        self.performance_history = deque(maxlen=100)
        self.lambda_decay = 0.9  # For Equation (3)
    
    def update_state(self, observation: Dict[str, float]):
        """Update student state using Equation (3)"""
        # Convert observation to vector
        obs_vector = np.array([
            observation.get('assessment_score', 0.5),
            observation.get('time_on_task', 0.5),
            observation.get('help_requests', 0.0),
            observation.get('completion_rate', 0.5),
            observation.get('engagement_level', 0.5)
        ])
        
        # Pad or truncate to match state vector size
        if len(obs_vector) < len(self.state_vector):
            obs_vector = np.pad(obs_vector, (0, len(self.state_vector) - len(obs_vector)))
        else:
            obs_vector = obs_vector[:len(self.state_vector)]
        
        # Apply Equation (3): S_l(t+1) = λS_l(t) + (1-λ)obs(l,t)
        self.state_vector = (self.lambda_decay * self.state_vector + 
                           (1 - self.lambda_decay) * obs_vector)
        
        # Update competencies
        for competency, score in observation.items():
            if competency in ['network_security', 'malware_analysis', 'incident_response',
                            'digital_forensics', 'risk_assessment']:
                self.competencies[competency] = (
                    self.lambda_decay * self.competencies[competency] + 
                    (1 - self.lambda_decay) * score
                )
        
        # Store performance history
        self.performance_history.append({
            'timestamp': datetime.now(),
            'observation': observation.copy(),
            'state_norm': np.linalg.norm(self.state_vector)
        })
    
    def get_competency_level(self, competency: str) -> float:
        """Get current competency level"""
        return self.competencies.get(competency, 0.0)
    
    def predict_performance(self, content: EducationalContent) -> float:
        """Predict expected performance on content"""
        # Simple prediction based on difficulty and competencies
        difficulty_factor = 1.0 - content.difficulty_level
        
        # Check prerequisite satisfaction
        prereq_satisfaction = 1.0
        for prereq in content.prerequisites:
            prereq_competency = self.competencies.get(prereq.lower().replace(' ', '_'), 0.0)
            prereq_satisfaction *= prereq_competency
        
        # Combine factors
        predicted_performance = (difficulty_factor + prereq_satisfaction) / 2.0
        
        return min(1.0, max(0.0, predicted_performance))

class ReinforcementLearningAgent:
    """RL agent for curriculum path optimization"""
    
    def __init__(self, state_size: int = 50, action_size: int = 100):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = 0.01
        self.gamma = 0.95  # Discount factor
        self.epsilon = 0.1  # Exploration rate
        
        # Q-table (in real implementation, use neural network)
        self.q_table = np.random.normal(0, 0.01, (state_size, action_size))
        
    def choose_action(self, state: np.ndarray, available_actions: List[int]) -> int:
        """Choose action using ε-greedy policy"""
        if np.random.random() < self.epsilon:
            # Exploration: random action from available actions
            return np.random.choice(available_actions)
        else:
            # Exploitation: best action from available actions
            state_idx = self._state_to_index(state)
            q_values = self.q_table[state_idx]
            
            # Filter Q-values for available actions only
            available_q_values = [(action, q_values[action]) for action in available_actions]
            best_action = max(available_q_values, key=lambda x: x[1])[0]
            
            return best_action
    
    def update_q_value(self, state: np.ndarray, action: int, reward: float, 
                      next_state: np.ndarray):
        """Update Q-value using Equation (4)"""
        state_idx = self._state_to_index(state)
        next_state_idx = self._state_to_index(next_state)
        
        # Q(s,a) = Q(s,a) + η[r + γmax_a'Q(s',a') - Q(s,a)]
        current_q = self.q_table[state_idx, action]
        max_next_q = np.max(self.q_table[next_state_idx])
        
        target = reward + self.gamma * max_next_q
        self.q_table[state_idx, action] += self.learning_rate * (target - current_q)
    
    def _state_to_index(self, state: np.ndarray) -> int:
        """Convert continuous state to discrete index"""
        # Simple hash-based discretization
        state_hash = hash(tuple(np.round(state, 2))) % self.state_size
        return abs(state_hash)

class AdaptiveLearningEngine:
    """Main adaptive learning engine"""
    
    def __init__(self):
        self.student_models = {}
        self.rl_agent = ReinforcementLearningAgent()
        self.content_database = []
        self.personalization_weights = {
            'difficulty_preference': 0.3,
            'content_type_preference': 0.2,
            'learning_style': 0.2,
            'competency_gap': 0.3
        }
    
    def register_student(self, learner_profile: LearnerProfile):
        """Register a new student"""
        self.student_models[learner_profile.learner_id] = StudentModel(learner_profile.learner_id)
        
        # Initialize student model with profile data
        student_model = self.student_models[learner_profile.learner_id]
        student_model.learning_style = learner_profile.learning_style
        
        for competency, level in learner_profile.competencies.items():
            student_model.competencies[competency] = level
    
    def recommend_content(self, learner_id: str, available_content: List[EducationalContent],
                         num_recommendations: int = 5) -> List[EducationalContent]:
        """Recommend personalized content for learner"""
        if learner_id not in self.student_models:
            logger.warning(f"Student {learner_id} not found, using default recommendations")
            return available_content[:num_recommendations]
        
        student_model = self.student_models[learner_id]
        
        # Score each content item
        content_scores = []
        for content in available_content:
            score = self._calculate_content_score(student_model, content)
            content_scores.append((content, score))
        
        # Sort by score and return top recommendations
        content_scores.sort(key=lambda x: x[1], reverse=True)
        recommendations = [content for content, score in content_scores[:num_recommendations]]
        
        return recommendations
    
    def _calculate_content_score(self, student_model: StudentModel, 
                               content: EducationalContent) -> float:
        """Calculate personalized content score"""
        # Difficulty matching
        predicted_performance = student_model.predict_performance(content)
        difficulty_score = 1.0 - abs(0.7 - predicted_performance)  # Target 70% performance
        
        # Content type preference
        content_type_pref = student_model.learning_style.get(content.content_type, 0.5)
        
        # Threat relevance
        threat_relevance = content.threat_relevance
        
        # Competency gap analysis
        competency_gaps = []
        for objective in content.learning_objectives:
            objective_key = objective.lower().replace(' ', '_')
            current_level = student_model.get_competency_level(objective_key)
            gap = max(0, 0.8 - current_level)  # Target 80% competency
            competency_gaps.append(gap)
        
        avg_competency_gap = np.mean(competency_gaps) if competency_gaps else 0.5
        
        # Weighted combination
        total_score = (
            self.personalization_weights['difficulty_preference'] * difficulty_score +
            self.personalization_weights['content_type_preference'] * content_type_pref +
            self.personalization_weights['learning_style'] * threat_relevance +
            self.personalization_weights['competency_gap'] * avg_competency_gap
        )
        
        return total_score
    
    def update_student_progress(self, learner_id: str, content_id: str, 
                              performance_data: Dict[str, float]):
        """Update student progress and model"""
        if learner_id not in self.student_models:
            logger.warning(f"Student {learner_id} not found")
            return
        
        student_model = self.student_models[learner_id]
        
        # Update student state
        observation = {
            'assessment_score': performance_data.get('score', 0.5),
            'time_on_task': performance_data.get('time_spent', 0.5) / 60.0,  # Normalize to hours
            'help_requests': performance_data.get('help_requests', 0) / 10.0,  # Normalize
            'completion_rate': performance_data.get('completion_rate', 0.5),
            'engagement_level': performance_data.get('engagement', 0.5)
        }
        
        student_model.update_state(observation)
        
        # Calculate reward for RL agent
        reward = self._calculate_learning_reward(performance_data)
        
        # Update RL agent (simplified - in practice, need previous state and action)
        # self.rl_agent.update_q_value(prev_state, action, reward, current_state)
        
        logger.info(f"Updated progress for student {learner_id}: score={observation['assessment_score']}")
    
    def _calculate_learning_reward(self, performance_data: Dict[str, float]) -> float:
        """Calculate reward signal for RL agent"""
        score = performance_data.get('score', 0.0)
        completion = performance_data.get('completion_rate', 0.0)
        engagement = performance_data.get('engagement', 0.0)
        
        # Reward function balancing performance and engagement
        reward = 0.5 * score + 0.3 * completion + 0.2 * engagement
        
        # Bonus for consistent performance
        if score > 0.8 and completion > 0.9:
            reward += 0.1
        
        return reward

# =============================================================================
# Curriculum Generation Layer
# =============================================================================

class CurriculumOptimizer:
    """Optimizes curriculum using constraint satisfaction"""
    
    def __init__(self):
        self.constraints = {
            'max_duration': 480,  # 8 hours max
            'min_coverage': 0.8,  # 80% topic coverage
            'difficulty_progression': True,
            'prerequisite_satisfaction': True
        }
    
    def optimize_curriculum(self, learner_id: str, content_pool: List[EducationalContent],
                          student_model: StudentModel) -> List[EducationalContent]:
        """Optimize curriculum using Equation (5)"""
        # This is a simplified version of the optimization problem
        # In practice, use proper optimization libraries like CVXPY
        
        n_content = len(content_pool)
        if n_content == 0:
            return []
        
        # Calculate learning gains for each content
        learning_gains = []
        for content in content_pool:
            gain = self._calculate_learning_gain(student_model, content)
            learning_gains.append(gain)
        
        # Simple greedy optimization respecting constraints
        selected_content = []
        selected_indices = set()
        total_duration = 0
        
        # Sort by learning gain
        sorted_indices = sorted(range(n_content), 
                              key=lambda i: learning_gains[i], reverse=True)
        
        for idx in sorted_indices:
            content = content_pool[idx]
            
            # Check duration constraint
            if total_duration + content.estimated_duration > self.constraints['max_duration']:
                continue
            
            # Check prerequisite constraint
            if not self._check_prerequisites(content, selected_content):
                continue
            
            selected_content.append(content)
            selected_indices.add(idx)
            total_duration += content.estimated_duration
            
            # Stop if we have enough content
            if len(selected_content) >= 10:  # Max 10 items
                break
        
        # Ensure difficulty progression
        if self.constraints['difficulty_progression']:
            selected_content.sort(key=lambda c: c.difficulty_level)
        
        return selected_content
    
    def _calculate_learning_gain(self, student_model: StudentModel, 
                               content: EducationalContent) -> float:
        """Calculate expected learning gain G(l_i, c_j)"""
        # Base gain from content quality
        base_gain = content.threat_relevance
        
        # Adjustment for student competency level
        avg_competency = np.mean(list(student_model.competencies.values()))
        competency_match = 1.0 - abs(content.difficulty_level - avg_competency)
        
        # Learning style match
        style_match = student_model.learning_style.get(content.content_type, 0.5)
        
        # Novelty factor (higher gain for new topics)
        novelty = 1.0  # Simplified - should check if student has seen similar content
        
        total_gain = base_gain * competency_match * style_match * novelty
        return total_gain
    
    def _check_prerequisites(self, content: EducationalContent, 
                           selected_content: List[EducationalContent]) -> bool:
        """Check if prerequisites are satisfied"""
        if not content.prerequisites:
            return True
        
        # Check if any selected content covers the prerequisites
        covered_topics = set()
        for selected in selected_content:
            covered_topics.update(selected.learning_objectives)
        
        for prereq in content.prerequisites:
            prereq_covered = any(prereq.lower() in topic.lower() 
                               for topic in covered_topics)
            if not prereq_covered:
                return False
        
        return True

class CurriculumGenerator:
    """Main curriculum generation component"""
    
    def __init__(self):
        self.content_generator = ContentGenerator()
        self.optimizer = CurriculumOptimizer()
        self.threat_aggregator = ThreatIntelligenceAggregator()
        self.adaptive_engine = AdaptiveLearningEngine()
        
        # Initialize threat intelligence sources
        self.threat_aggregator.add_source(MITREATTACKSource())
        self.threat_aggregator.add_source(CISAKEVSource())
    
    def generate_curriculum(self, learner_profile: LearnerProfile) -> CurriculumModule:
        """Generate personalized curriculum for learner"""
        logger.info(f"Generating curriculum for learner {learner_profile.learner_id}")
        
        # Register student with adaptive engine
        self.adaptive_engine.register_student(learner_profile)
        
        # Fetch current threat intelligence
        threats = self.threat_aggregator.aggregate_threats()
        logger.info(f"Processing {len(threats)} threat intelligence items")
        
        # Generate content from threats
        content_pool = []
        for threat in threats[:20]:  # Limit to top 20 threats
            for content_type in ['concept', 'exercise', 'assessment']:
                try:
                    content = self.content_generator.generate_content(threat, content_type)
                    content_pool.append(content)
                except Exception as e:
                    logger.error(f"Error generating content for {threat.threat_id}: {e}")
        
        logger.info(f"Generated {len(content_pool)} content items")
        
        # Get student model
        student_model = self.adaptive_engine.student_models[learner_profile.learner_id]
        
        # Optimize curriculum selection
        selected_content = self.optimizer.optimize_curriculum(
            learner_profile.learner_id, content_pool, student_model
        )
        
        # Create curriculum module
        curriculum = CurriculumModule(
            module_id=f"curriculum_{learner_profile.learner_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            title=f"Personalized Cybersecurity Curriculum for {learner_profile.name}",
            description="Adaptive cybersecurity curriculum based on current threat intelligence",
            content_items=selected_content,
            threat_intelligence=threats[:10],  # Include relevant threats
            learning_path=[content.content_id for content in selected_content],
            assessment_criteria={
                'knowledge_retention': 0.3,
                'practical_application': 0.4,
                'threat_recognition': 0.3
            },
            personalization_factors={
                'experience_level': learner_profile.experience_level,
                'learning_preferences': learner_profile.preferences,
                'competency_focus': max(learner_profile.competencies.items(), 
                                      key=lambda x: x[1], default=('general', 0.5))[0]
            }
        )
        
        logger.info(f"Generated curriculum with {len(selected_content)} content items")
        return curriculum

# =============================================================================
# Evaluation Metrics
# =============================================================================

class MetricsCalculator:
    """Calculates evaluation metrics as defined in the paper"""
    
    @staticmethod
    def threat_aware_learning_effectiveness(current_scores: List[float],
                                          historical_scores: List[float],
                                          max_score: float = 100.0,
                                          baseline_scores: List[float] = None,
                                          currency_weight: float = 0.9) -> float:
        """Calculate Threat-Aware Learning Effectiveness (Equation 7)"""
        if not current_scores or not historical_scores:
            return 0.0
        
        if baseline_scores is None:
            baseline_scores = [0.0] * len(current_scores)
        
        gains = []
        for i, (current, historical, baseline) in enumerate(
            zip(current_scores, historical_scores, baseline_scores)
        ):
            if max_score - baseline > 0:
                gain = ((current - historical) / (max_score - baseline)) * currency_weight
                gains.append(gain)
        
        return np.mean(gains) if gains else 0.0
    
    @staticmethod
    def adaptive_curriculum_convergence_rate(time_to_optimal: float,
                                           initial_error: float,
                                           final_error: float) -> float:
        """Calculate Adaptive Curriculum Convergence Rate (Equation 8)"""
        if time_to_optimal <= 0 or initial_error <= 0 or final_error <= 0:
            return 0.0
        
        convergence_rate = (1 / time_to_optimal) * np.log(initial_error / final_error)
        return max(0.0, convergence_rate)
    
    @staticmethod
    def threat_intelligence_integration_latency(threat_emergence_times: List[datetime],
                                              curriculum_update_times: List[datetime],
                                              severity_weights: List[float]) -> float:
        """Calculate Threat Intelligence Integration Latency (Equation 9)"""
        if not threat_emergence_times or not curriculum_update_times:
            return float('inf')
        
        latencies = []
        for emergence, update, weight in zip(
            threat_emergence_times, curriculum_update_times, severity_weights
        ):
            latency = (update - emergence).total_seconds() / 3600.0  # Convert to hours
            weighted_latency = latency * weight
            latencies.append(weighted_latency)
        
        return np.mean(latencies) if latencies else float('inf')
    
    @staticmethod
    def skill_transfer_coefficient(novel_scenario_performance: List[float],
                                 trained_scenario_performance: List[float],
                                 complexity_factors: List[float]) -> float:
        """Calculate Skill Transfer Coefficient (Equation 10)"""
        if not novel_scenario_performance or not trained_scenario_performance:
            return 0.0
        
        transfer_coefficients = []
        for novel, trained, complexity in zip(
            novel_scenario_performance, trained_scenario_performance, complexity_factors
        ):
            if trained > 0:
                coefficient = (novel / trained) * complexity
                transfer_coefficients.append(coefficient)
        
        return np.mean(transfer_coefficients) if transfer_coefficients else 0.0
    
    @staticmethod
    def threat_pattern_recognition_accuracy(correct_classifications: List[int],
                                          total_threats: List[int],
                                          confidence_scores: List[float]) -> float:
        """Calculate Threat Pattern Recognition Accuracy (Equation 11)"""
        if not correct_classifications or not total_threats:
            return 0.0
        
        weighted_accuracies = []
        for correct, total, confidence in zip(
            correct_classifications, total_threats, confidence_scores
        ):
            if total > 0:
                accuracy = (correct / total) * confidence
                weighted_accuracies.append(accuracy)
        
        return np.mean(weighted_accuracies) if weighted_accuracies else 0.0

# =============================================================================
# Main TeachSecure-CTI System
# =============================================================================

class TeachSecureCTI:
    """Main TeachSecure-CTI system"""
    
    def __init__(self, config_file: str = None):
        """Initialize TeachSecure-CTI system"""
        self.config = self._load_config(config_file)
        
        # Initialize components
        self.curriculum_generator = CurriculumGenerator()
        self.metrics_calculator = MetricsCalculator()
        self.database = self._initialize_database()
        
        # Performance tracking
        self.performance_metrics = {}
        self.system_logs = []
        
        logger.info("TeachSecure-CTI system initialized successfully")
    
    def _load_config(self, config_file: str) -> Dict[str, Any]:
        """Load system configuration"""
        default_config = {
            'threat_update_interval': 3600,  # 1 hour
            'max_content_items': 50,
            'learning_rate': 0.01,
            'convergence_threshold': 0.05,
            'database_path': 'teachsecure_cti.db'
        }
        
        if config_file and Path(config_file).exists():
            with open(config_file, 'r') as f:
                user_config = yaml.safe_load(f)
                default_config.update(user_config)
        
        return default_config
    
    def _initialize_database(self) -> sqlite3.Connection:
        """Initialize SQLite database for persistence"""
        db_path = self.config['database_path']
        conn = sqlite3.connect(db_path, check_same_thread=False)
        
        # Create tables
        conn.execute('''
            CREATE TABLE IF NOT EXISTS learner_profiles (
                learner_id TEXT PRIMARY KEY,
                name TEXT,
                experience_level TEXT,
                learning_style TEXT,
                competencies TEXT,
                preferences TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.execute('''
            CREATE TABLE IF NOT EXISTS curricula (
                curriculum_id TEXT PRIMARY KEY,
                learner_id TEXT,
                title TEXT,
                content_items TEXT,
                threat_intelligence TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (learner_id) REFERENCES learner_profiles (learner_id)
            )
        ''')
        
        conn.execute('''
            CREATE TABLE IF NOT EXISTS performance_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                learner_id TEXT,
                content_id TEXT,
                score REAL,
                completion_time INTEGER,
                engagement_level REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (learner_id) REFERENCES learner_profiles (learner_id)
            )
        ''')
        
        conn.commit()
        return conn
    
    def register_learner(self, learner_profile: LearnerProfile) -> bool:
        """Register a new learner"""
        try:
            # Store in database
            self.database.execute('''
                INSERT OR REPLACE INTO learner_profiles 
                (learner_id, name, experience_level, learning_style, competencies, preferences)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                learner_profile.learner_id,
                learner_profile.name,
                learner_profile.experience_level,
                json.dumps(learner_profile.learning_style),
                json.dumps(learner_profile.competencies),
                json.dumps(learner_profile.preferences)
            ))
            self.database.commit()
            
            # Register with adaptive engine
            self.curriculum_generator.adaptive_engine.register_student(learner_profile)
            
            logger.info(f"Registered learner: {learner_profile.learner_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error registering learner {learner_profile.learner_id}: {e}")
            return False
    
    def generate_personalized_curriculum(self, learner_id: str) -> Optional[CurriculumModule]:
        """Generate personalized curriculum for a learner"""
        try:
            # Retrieve learner profile
            cursor = self.database.execute(
                'SELECT * FROM learner_profiles WHERE learner_id = ?', 
                (learner_id,)
            )
            row = cursor.fetchone()
            
            if not row:
                logger.error(f"Learner {learner_id} not found")
                return None
            
            # Reconstruct learner profile
            learner_profile = LearnerProfile(
                learner_id=row[0],
                name=row[1],
                experience_level=row[2],
                learning_style=json.loads(row[3]),
                competencies=json.loads(row[4]),
                preferences=json.loads(row[5])
            )
            
            # Generate curriculum
            curriculum = self.curriculum_generator.generate_curriculum(learner_profile)
            
            # Store curriculum in database
            self.database.execute('''
                INSERT INTO curricula (curriculum_id, learner_id, title, content_items, threat_intelligence)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                curriculum.module_id,
                learner_id,
                curriculum.title,
                json.dumps([item.__dict__ for item in curriculum.content_items]),
                json.dumps([threat.__dict__ for threat in curriculum.threat_intelligence])
            ))
            self.database.commit()
            
            logger.info(f"Generated curriculum {curriculum.module_id} for learner {learner_id}")
            return curriculum
            
        except Exception as e:
            logger.error(f"Error generating curriculum for {learner_id}: {e}")
            return None
    
    def update_learner_progress(self, learner_id: str, content_id: str,
                              performance_data: Dict[str, float]) -> bool:
        """Update learner progress and adapt curriculum"""
        try:
            # Store performance data
            self.database.execute('''
                INSERT INTO performance_data 
                (learner_id, content_id, score, completion_time, engagement_level)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                learner_id,
                content_id,
                performance_data.get('score', 0.0),
                performance_data.get('completion_time', 0),
                performance_data.get('engagement_level', 0.0)
            ))
            self.database.commit()
            
            # Update adaptive engine
            self.curriculum_generator.adaptive_engine.update_student_progress(
                learner_id, content_id, performance_data
            )
            
            logger.info(f"Updated progress for learner {learner_id}, content {content_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating progress for {learner_id}: {e}")
            return False
    
    def calculate_system_metrics(self, learner_id: str = None) -> Dict[str, float]:
        """Calculate system performance metrics"""
        metrics = {}
        
        try:
            # Query performance data
            if learner_id:
                cursor = self.database.execute(
                    'SELECT score, engagement_level FROM performance_data WHERE learner_id = ?',
                    (learner_id,)
                )
            else:
                cursor = self.database.execute(
                    'SELECT score, engagement_level FROM performance_data'
                )
            
            rows = cursor.fetchall()
            
            if rows:
                scores = [row[0] for row in rows]
                engagement_levels = [row[1] for row in rows]
                
                metrics['average_score'] = np.mean(scores)
                metrics['score_std'] = np.std(scores)
                metrics['average_engagement'] = np.mean(engagement_levels)
                metrics['engagement_std'] = np.std(engagement_levels)
                metrics['total_interactions'] = len(rows)
                
                # Calculate threat-aware learning effectiveness (simplified)
                if len(scores) >= 2:
                    current_scores = scores[-len(scores)//2:]
                    historical_scores = scores[:len(scores)//2]
                    
                    metrics['threat_aware_effectiveness'] = \
                        self.metrics_calculator.threat_aware_learning_effectiveness(
                            current_scores, historical_scores
                        )
            
            logger.info(f"Calculated metrics: {metrics}")
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
            return {}
    
    def get_learner_recommendations(self, learner_id: str, 
                                  num_recommendations: int = 5) -> List[EducationalContent]:
        """Get content recommendations for learner"""
        try:
            # Get recent curriculum for learner
            cursor = self.database.execute(
                'SELECT content_items FROM curricula WHERE learner_id = ? ORDER BY created_at DESC LIMIT 1',
                (learner_id,)
            )
            row = cursor.fetchone()
            
            if not row:
                logger.warning(f"No curriculum found for learner {learner_id}")
                return []
            
            # Reconstruct content items
            content_data = json.loads(row[0])
            available_content = []
            
            for item_data in content_data:
                content = EducationalContent(**item_data)
                available_content.append(content)
            
            # Get recommendations from adaptive engine
            recommendations = self.curriculum_generator.adaptive_engine.recommend_content(
                learner_id, available_content, num_recommendations
            )
            
            return recommendations
            
        except Exception as e:
            logger.error(f"Error getting recommendations for {learner_id}: {e}")
            return []
    
    def export_curriculum(self, curriculum_id: str, format: str = 'json') -> Optional[str]:
        """Export curriculum in specified format"""
        try:
            cursor = self.database.execute(
                'SELECT * FROM curricula WHERE curriculum_id = ?',
                (curriculum_id,)
            )
            row = cursor.fetchone()
            
            if not row:
                logger.error(f"Curriculum {curriculum_id} not found")
                return None
            
            curriculum_data = {
                'curriculum_id': row[0],
                'learner_id': row[1],
                'title': row[2],
                'content_items': json.loads(row[3]),
                'threat_intelligence': json.loads(row[4]),
                'created_at': row[5]
            }
            
            if format == 'json':
                return json.dumps(curriculum_data, indent=2, default=str)
            elif format == 'yaml':
                return yaml.dump(curriculum_data, default_flow_style=False)
            else:
                logger.error(f"Unsupported export format: {format}")
                return None
                
        except Exception as e:
            logger.error(f"Error exporting curriculum {curriculum_id}: {e}")
            return None
    
    def close(self):
        """Clean up resources"""
        if hasattr(self, 'database'):
            self.database.close()
        logger.info("TeachSecure-CTI system closed")

# =============================================================================
# Example Usage and Demo
# =============================================================================

def create_sample_learner() -> LearnerProfile:
    """Create a sample learner profile for demonstration"""
    return LearnerProfile(
        learner_id="student_001",
        name="Alice Johnson",
        experience_level="intermediate",
        learning_style={
            "visual": 0.6,
            "auditory": 0.2,
            "kinesthetic": 0.4,
            "reading": 0.5
        },
        competencies={
            "network_security": 0.7,
            "malware_analysis": 0.5,
            "incident_response": 0.6,
            "digital_forensics": 0.4,
            "risk_assessment": 0.8
        },
        preferences={
            "difficulty_level": "medium",
            "content_types": ["concept", "exercise"],
            "session_duration": 60
        }
    )

def demo_teachsecure_cti():
    """Demonstrate TeachSecure-CTI functionality"""
    print("=" * 60)
    print("TeachSecure-CTI Demonstration")
    print("=" * 60)
    
    # Initialize system
    system = TeachSecureCTI()
    
    try:
        # Create and register sample learner
        learner = create_sample_learner()
        print(f"\n1. Registering learner: {learner.name}")
        success = system.register_learner(learner)
        print(f"   Registration successful: {success}")
        
        # Generate personalized curriculum
        print(f"\n2. Generating personalized curriculum...")
        curriculum = system.generate_personalized_curriculum(learner.learner_id)
        
        if curriculum:
            print(f"   Generated curriculum: {curriculum.title}")
            print(f"   Number of content items: {len(curriculum.content_items)}")
            print(f"   Number of threat intelligence items: {len(curriculum.threat_intelligence)}")
            
            # Display first few content items
            print(f"\n   Sample content items:")
            for i, content in enumerate(curriculum.content_items[:3]):
                print(f"   - {content.title} (Difficulty: {content.difficulty_level:.2f})")
        
        # Simulate learner progress
        print(f"\n3. Simulating learner progress...")
        if curriculum and curriculum.content_items:
            for i, content in enumerate(curriculum.content_items[:3]):
                performance_data = {
                    'score': np.random.uniform(0.6, 0.95),
                    'completion_time': np.random.randint(15, 45),
                    'engagement_level': np.random.uniform(0.7, 1.0)
                }
                
                success = system.update_learner_progress(
                    learner.learner_id, content.content_id, performance_data
                )
                print(f"   Updated progress for content {i+1}: {success}")
        
        # Calculate metrics
        print(f"\n4. Calculating system metrics...")
        metrics = system.calculate_system_metrics(learner.learner_id)
        for metric_name, value in metrics.items():
            print(f"   {metric_name}: {value:.3f}")
        
        # Get recommendations
        print(f"\n5. Getting content recommendations...")
        recommendations = system.get_learner_recommendations(learner.learner_id, 3)
        for i, rec in enumerate(recommendations):
            print(f"   Recommendation {i+1}: {rec.title}")
        
        # Export curriculum
        if curriculum:
            print(f"\n6. Exporting curriculum...")
            exported = system.export_curriculum(curriculum.module_id, 'json')
            if exported:
                print(f"   Export successful (length: {len(exported)} characters)")
        
        print(f"\n✓ Demo completed successfully!")
        
    except Exception as e:
        print(f"\n✗ Demo failed with error: {e}")
        
    finally:
        system.close()

if __name__ == "__main__":
    # Run demonstration
    demo_teachsecure_cti()
