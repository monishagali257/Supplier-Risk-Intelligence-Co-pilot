# COMPLETE IMPLEMENTATION CODE
# Part 2: AI Agents & Risk Analysis

"""
Production-ready AI agent implementation with Nemotron/Mistral
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from dataclasses import dataclass
from datetime import datetime
import json

# ============================================================================
# FILE: agents/model_loader.py
# ============================================================================

class ModelLoader:
    """Load and configure LLM for inference"""
    
    def __init__(self, model_name: str, use_4bit: bool = True):
        self.model_name = model_name
        self.use_4bit = use_4bit
        self.model = None
        self.tokenizer = None
        
    def load_model(self):
        """Load model with optional quantization"""
        
        print(f"Loading model: {self.model_name}")
        
        # Configure quantization
        if self.use_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            quantization_config = None
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16 if not self.use_4bit else None
        )
        
        print(f"✓ Model loaded on device: {self.model.device}")
        
        return self.model, self.tokenizer

# ============================================================================
# FILE: agents/base_agent.py
# ============================================================================

@dataclass
class AgentResponse:
    """Structured response from an agent"""
    agent_name: str
    analysis: str
    risk_score: int  # 0-100
    confidence: float  # 0-1
    risk_factors: List[str]
    recommendations: List[str]
    supporting_data: Dict[str, Any]
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

class BaseAgent:
    """Base class for all risk analysis agents"""
    
    def __init__(
        self, 
        name: str, 
        model, 
        tokenizer,
        specialty: str,
        risk_weight: float = 1.0
    ):
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.specialty = specialty
        self.risk_weight = risk_weight
        
    def generate_response(
        self, 
        prompt: str, 
        max_tokens: int = 500,
        temperature: float = 0.7
    ) -> str:
        """Generate text response from model"""
        
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the answer part (after the prompt)
        if "[/INST]" in response:  # format
            response = response.split("[/INST]")[-1].strip()
        elif "Answer:" in response:
            response = response.split("Answer:")[-1].strip()
        
        return response
    
    def analyze(self, supplier_data: Dict) -> AgentResponse:
        """Override in subclass"""
        raise NotImplementedError

# ============================================================================
# FILE: agents/financial_agent.py
# ============================================================================

class FinancialRiskAgent(BaseAgent):
    """Analyzes financial health and bankruptcy risk"""
    
    def __init__(self, model, tokenizer):
        super().__init__(
            name="Financial Risk Analyzer",
            model=model,
            tokenizer=tokenizer,
            specialty="financial health, credit risk, and insolvency prediction",
            risk_weight=0.25
        )
    
    def calculate_financial_score(self, supplier_data: Dict) -> int:
        """Calculate financial risk score from data"""
        
        # Extract financial metrics
        tier = supplier_data.get('tier_level', 3)
        annual_spend = supplier_data.get('annual_spend', 0)
        payment_terms = supplier_data.get('payment_terms', 'Net 30')
        
        # Base risk by tier (tier 1 assumed more stable)
        tier_risk = {1: 15, 2: 25, 3: 40, 4: 55}.get(tier, 50)
        
        # Payment terms risk
        terms_days = int(payment_terms.split()[-1]) if 'Net' in payment_terms else 30
        payment_risk = min(terms_days / 90 * 30, 30)  # Max 30 points
        
        # Spend concentration risk (lower spend = higher risk)
        spend_risk = max(0, 30 - (annual_spend / 100000) * 5)
        spend_risk = min(spend_risk, 30)
        
        # Random component to simulate market volatility
        market_volatility = np.random.normal(0, 10)
        
        total_risk = tier_risk + payment_risk + spend_risk + market_volatility
        return int(np.clip(total_risk, 0, 100))
    
    def analyze(self, supplier_data: Dict) -> AgentResponse:
        """Perform financial risk analysis"""
        
        # Calculate score
        risk_score = self.calculate_financial_score(supplier_data)
        
        # Build context for LLM
        context = f"""
Supplier: {supplier_data.get('name', 'Unknown')}
Tier Level: {supplier_data.get('tier_level', 'N/A')}
Annual Spend: ${supplier_data.get('annual_spend', 0):,.2f}
Payment Terms: {supplier_data.get('payment_terms', 'N/A')}
Country: {supplier_data.get('country', 'N/A')}
Contract End Date: {supplier_data.get('contract_end_date', 'N/A')}

Financial Risk Score: {risk_score}/100
"""
        
        # Generate analysis
        prompt = f"""<s>[INST] You are a financial risk analyst for a manufacturing company's supply chain.

Analyze this supplier's financial risk:

{context}

Provide a concise analysis covering:
1. Key financial risk factors
2. Likelihood of payment delays or supplier insolvency
3. Specific recommendations to mitigate financial risk

Keep your response focused and actionable (under 150 words). [/INST]

Analysis:"""
        
        analysis = self.generate_response(prompt, max_tokens=300)
        
        # Extract risk factors
        risk_factors = []
        if risk_score > 70:
            risk_factors.append("High financial instability risk")
        if supplier_data.get('payment_terms', '').startswith('Net 9'):
            risk_factors.append("Extended payment terms indicating cash flow issues")
        if supplier_data.get('tier_level', 3) >= 3:
            risk_factors.append("Lower-tier supplier with less financial transparency")
        if supplier_data.get('annual_spend', 0) < 50000:
            risk_factors.append("Low annual spend may indicate limited relationship")
        
        # Generate recommendations
        recommendations = []
        if risk_score > 70:
            recommendations.append("Request updated financial statements and credit report")
            recommendations.append("Consider requiring letter of credit for large orders")
        if risk_score > 50:
            recommendations.append("Increase monitoring frequency to monthly")
            recommendations.append("Identify backup suppliers immediately")
        recommendations.append("Verify business continuity and insurance coverage")
        
        return AgentResponse(
            agent_name=self.name,
            analysis=analysis,
            risk_score=risk_score,
            confidence=0.85,
            risk_factors=risk_factors,
            recommendations=recommendations,
            supporting_data={
                "tier_level": supplier_data.get('tier_level'),
                "annual_spend": supplier_data.get('annual_spend'),
                "payment_terms": supplier_data.get('payment_terms')
            }
        )

# ============================================================================
# FILE: agents/operational_agent.py
# ============================================================================

class OperationalRiskAgent(BaseAgent):
    """Analyzes delivery performance and operational reliability"""
    
    def __init__(self, model, tokenizer):
        super().__init__(
            name="Operational Risk Analyzer",
            model=model,
            tokenizer=tokenizer,
            specialty="delivery performance, quality metrics, and operational reliability",
            risk_weight=0.35
        )
    
    def calculate_operational_score(self, performance_data: pd.DataFrame) -> int:
        """Calculate operational risk from performance history"""
        
        if performance_data.empty:
            return 50  # Default if no data
        
        # Recent performance (last 3 months)
        recent = performance_data.head(3)
        
        # On-time delivery risk (inverse of OTR)
        avg_otr = recent['on_time_delivery_rate'].mean()
        otr_risk = (1 - avg_otr) * 100
        
        # Lead time variance risk
        avg_variance = recent['lead_time_variance_days'].mean()
        variance_risk = min(avg_variance / 5 * 30, 30)  # Max 30 points
        
        # Quality risk (defect rate)
        avg_defect_rate = recent['defect_rate'].mean()
        defect_risk = min(avg_defect_rate * 10000, 25)  # Max 25 points
        
        # Response time risk
        avg_response = recent['average_response_time_hours'].mean()
        response_risk = min(avg_response / 48 * 20, 20)  # Max 20 points
        
        total_risk = otr_risk + variance_risk + defect_risk + response_risk
        return int(np.clip(total_risk, 0, 100))
    
    def analyze(
        self, 
        supplier_data: Dict, 
        performance_data: pd.DataFrame
    ) -> AgentResponse:
        """Perform operational risk analysis"""
        
        # Calculate score
        risk_score = self.calculate_operational_score(performance_data)
        
        # Calculate key metrics
        recent = performance_data.head(3)
        avg_otr = recent['on_time_delivery_rate'].mean() * 100
        avg_lead_time = recent['average_lead_time_days'].mean()
        avg_quality = recent['quality_score'].mean()
        
        # Build context
        context = f"""
Supplier: {supplier_data.get('name', 'Unknown')}
Tier Level: {supplier_data.get('tier_level', 'N/A')}

Recent Performance (Last 3 Months):
- On-Time Delivery Rate: {avg_otr:.1f}%
- Average Lead Time: {avg_lead_time:.1f} days
- Quality Score: {avg_quality:.0f}/100
- Defect Rate: {recent['defect_rate'].mean():.4f}

Operational Risk Score: {risk_score}/100
"""
        
        prompt = f"""<s>[INST] You are an operations analyst for a manufacturing supply chain.

Analyze this supplier's operational performance:

{context}

Provide a concise analysis covering:
1. Key operational risks and trends
2. Impact on production reliability
3. Specific actions to improve performance

Keep response focused and actionable (under 150 words). [/INST]

Analysis:"""
        
        analysis = self.generate_response(prompt, max_tokens=300)
        
        # Extract risk factors
        risk_factors = []
        if avg_otr < 85:
            risk_factors.append(f"Poor on-time delivery: {avg_otr:.1f}% (target: >95%)")
        if avg_lead_time > 30:
            risk_factors.append(f"Long lead times: {avg_lead_time:.0f} days")
        if avg_quality < 90:
            risk_factors.append(f"Quality concerns: {avg_quality:.0f}/100 score")
        if recent['defect_rate'].mean() > 0.001:
            risk_factors.append("Elevated defect rate")
        
        # Generate recommendations
        recommendations = []
        if risk_score > 70:
            recommendations.append("Immediate performance improvement plan required")
            recommendations.append("Consider alternative suppliers for critical components")
        if avg_otr < 90:
            recommendations.append("Implement penalty clauses for late deliveries")
            recommendations.append("Increase safety stock by 50%")
        if avg_quality < 92:
            recommendations.append("Schedule quality audit within 30 days")
            recommendations.append("Require supplier corrective action report")
        
        return AgentResponse(
            agent_name=self.name,
            analysis=analysis,
            risk_score=risk_score,
            confidence=0.90,
            risk_factors=risk_factors,
            recommendations=recommendations,
            supporting_data={
                "on_time_delivery_rate": float(avg_otr),
                "average_lead_time_days": float(avg_lead_time),
                "quality_score": float(avg_quality),
                "trend": "declining" if risk_score > 60 else "stable"
            }
        )

# ============================================================================
# FILE: agents/manager_agent.py
# ============================================================================

class ManagerAgent:
    """Orchestrates multiple specialist agents"""
    
    def __init__(
        self,
        model,
        tokenizer,
        financial_agent: FinancialRiskAgent,
        operational_agent: OperationalRiskAgent
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.financial_agent = financial_agent
        self.operational_agent = operational_agent
    
    def analyze_supplier(
        self,
        supplier_data: Dict,
        performance_data: pd.DataFrame = None
    ) -> Dict[str, Any]:
        """Comprehensive multi-agent supplier analysis"""
        
        print(f"\n{'='*70}")
        print(f"ANALYZING: {supplier_data.get('name', 'Unknown Supplier')}")
        print(f"{'='*70}\n")
        
        # Run all agents in parallel (or sequentially for demo)
        print("🤖 Running Financial Risk Analysis...")
        financial_response = self.financial_agent.analyze(supplier_data)
        
        print("🤖 Running Operational Risk Analysis...")
        if performance_data is not None and not performance_data.empty:
            operational_response = self.operational_agent.analyze(
                supplier_data, performance_data
            )
        else:
            # Create dummy response if no performance data
            operational_response = AgentResponse(
                agent_name="Operational Risk Analyzer",
                analysis="No historical performance data available",
                risk_score=50,
                confidence=0.0,
                risk_factors=["Insufficient performance history"],
                recommendations=["Collect baseline performance data"],
                supporting_data={}
            )
        
        # Calculate composite risk score
        overall_risk_score = int(
            financial_response.risk_score * 0.25 +
            operational_response.risk_score * 0.35 +
            40  # Placeholder for geo and quality (not implemented yet)
        )
        
        # Determine risk level
        if overall_risk_score >= 80:
            risk_level = "CRITICAL"
        elif overall_risk_score >= 60:
            risk_level = "HIGH"
        elif overall_risk_score >= 40:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        # Synthesize findings
        print("\n🔄 Synthesizing multi-agent analysis...\n")
        
        synthesis_prompt = f"""<s>[INST] You are a senior supply chain risk manager synthesizing input from multiple analysts.

Supplier: {supplier_data.get('name')}
Overall Risk Score: {overall_risk_score}/100
Risk Level: {risk_level}

Financial Analysis (Risk: {financial_response.risk_score}/100):
{financial_response.analysis}

Operational Analysis (Risk: {operational_response.risk_score}/100):
{operational_response.analysis}

Provide an executive summary that:
1. Highlights the top 3 risks to production continuity
2. States clear go/no-go recommendation for this supplier
3. Outlines immediate next steps (if any)

Keep response concise and actionable (under 200 words). [/INST]

Executive Summary:"""
        
        inputs = self.tokenizer(
            synthesis_prompt, 
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=400,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        executive_summary = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "[/INST]" in executive_summary:
            executive_summary = executive_summary.split("[/INST]")[-1].strip()
        
        # Compile results
        result = {
            "supplier_id": supplier_data.get('supplier_id'),
            "supplier_name": supplier_data.get('name'),
            "assessment_date": datetime.now().isoformat(),
            "overall_risk_score": overall_risk_score,
            "risk_level": risk_level,
            "executive_summary": executive_summary,
            "agent_analyses": {
                "financial": {
                    "risk_score": financial_response.risk_score,
                    "analysis": financial_response.analysis,
                    "risk_factors": financial_response.risk_factors,
                    "recommendations": financial_response.recommendations
                },
                "operational": {
                    "risk_score": operational_response.risk_score,
                    "analysis": operational_response.analysis,
                    "risk_factors": operational_response.risk_factors,
                    "recommendations": operational_response.recommendations
                }
            },
            "all_risk_factors": (
                financial_response.risk_factors + 
                operational_response.risk_factors
            ),
            "all_recommendations": (
                financial_response.recommendations + 
                operational_response.recommendations
            )
        }
        
        return result
    
    def format_report(self, analysis: Dict) -> str:
        """Format analysis into readable report"""
        
        report = f"""
{'='*70}
SUPPLIER RISK ASSESSMENT REPORT
{'='*70}

Supplier: {analysis['supplier_name']}
Supplier ID: {analysis['supplier_id']}
Assessment Date: {analysis['assessment_date'][:10]}

OVERALL RISK SCORE: {analysis['overall_risk_score']}/100
RISK LEVEL: {analysis['risk_level']}

{'='*70}
EXECUTIVE SUMMARY
{'='*70}
{analysis['executive_summary']}

{'='*70}
DETAILED FINDINGS
{'='*70}

FINANCIAL RISK (Score: {analysis['agent_analyses']['financial']['risk_score']}/100)
{'-'*70}
{analysis['agent_analyses']['financial']['analysis']}

Risk Factors:
""" + "\n".join(f"  • {factor}" for factor in analysis['agent_analyses']['financial']['risk_factors']) + f"""

Recommendations:
""" + "\n".join(f"  • {rec}" for rec in analysis['agent_analyses']['financial']['recommendations']) + f"""

OPERATIONAL RISK (Score: {analysis['agent_analyses']['operational']['risk_score']}/100)
{'-'*70}
{analysis['agent_analyses']['operational']['analysis']}

Risk Factors:
""" + "\n".join(f"  • {factor}" for factor in analysis['agent_analyses']['operational']['risk_factors']) + f"""

Recommendations:
""" + "\n".join(f"  • {rec}" for rec in analysis['agent_analyses']['operational']['recommendations']) + f"""

{'='*70}
END OF REPORT
{'='*70}
"""
        return report


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    # This would be run in a notebook or script with actual data
    
    example_usage = """
    # 1. Load Model
    loader = ModelLoader("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", use_4bit=True)
    model, tokenizer = loader.load_model()
    
    # 2. Create Agents
    financial_agent = FinancialRiskAgent(model, tokenizer)
    operational_agent = OperationalRiskAgent(model, tokenizer)
    manager = ManagerAgent(model, tokenizer, financial_agent, operational_agent)
    
    # 3. Load Data (from CSV generated earlier)
    suppliers = pd.read_csv("data/suppliers.csv")
    performance = pd.read_csv("data/performance_metrics.csv")
    
    # 4. Analyze a Supplier
    supplier = suppliers.iloc[0].to_dict()
    perf_data = performance[performance['supplier_id'] == supplier['supplier_id']]
    
    analysis = manager.analyze_supplier(supplier, perf_data)
    
    # 5. Print Report
    report = manager.format_report(analysis)
    print(report)
    
    # 6. Save Results
    with open(f"analysis_{supplier['supplier_id']}.json", 'w') as f:
        json.dump(analysis, f, indent=2, default=str)
    """
    
    print(example_usage)
