
# Supplier Risk Intelligence Copilot
# Part 1: Foundation & Data Generation

"""
This file contains production-ready code for the core system.
Organized by component for easy implementation.
"""

# ============================================================================
# FILE: requirements.txt
# ============================================================================

"""
# Core Dependencies
python>=3.11

# AI/ML
transformers>=4.36.0
torch>=2.1.0
accelerate>=0.25.0
bitsandbytes>=0.41.0
sentence-transformers>=2.2.2
langchain>=0.1.0
langchain-community>=0.0.10
chromadb>=0.4.22

# Backend
fastapi>=0.109.0
uvicorn[standard]>=0.27.0
sqlalchemy>=2.0.25
psycopg2-binary>=2.9.9
pydantic>=2.5.0
pydantic-settings>=2.1.0
alembic>=1.13.0

# Data Processing
pandas>=2.1.4
numpy>=1.26.2
polars>=0.20.0  # Optional, faster than pandas

# Visualization
streamlit>=1.30.0
plotly>=5.18.0
altair>=5.2.0
matplotlib>=3.8.2
seaborn>=0.13.0

# Utilities
python-dotenv>=1.0.0
requests>=2.31.0
httpx>=0.26.0
pyyaml>=6.0.1
python-multipart>=0.0.6

# Testing
pytest>=7.4.4
pytest-asyncio>=0.23.3
pytest-cov>=4.1.0

# Development
black>=23.12.1
ruff>=0.1.11
mypy>=1.8.0

# Optional: Production
redis>=5.0.1
celery>=5.3.4
gunicorn>=21.2.0

# Optional: Monitoring
prometheus-client>=0.19.0
"""

# ============================================================================
# FILE: config.py
# ============================================================================

from pydantic_settings import BaseSettings
from typing import Optional
import os

class Settings(BaseSettings):
    """Application configuration"""
    
    # App
    APP_NAME: str = "Supplier Risk Intelligence Copilot"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    # Database
    # DATABASE_URL: str = "postgresql://user:pass@localhost/supplier_risk"  # Prod
    
    # AI Model

    # MODEL_NAME: str = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"  # Prod
    USE_4BIT_QUANTIZATION: bool = True
    DEVICE: str = "cuda" if os.system("nvidia-smi") == 0 else "cpu"
    
    # Vector DB
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Risk Scoring
    FINANCIAL_RISK_WEIGHT: float = 0.25
    OPERATIONAL_RISK_WEIGHT: float = 0.35
    GEOPOLITICAL_RISK_WEIGHT: float = 0.20
    QUALITY_RISK_WEIGHT: float = 0.20
    
    # Monitoring
    MONITORING_INTERVAL_HOURS: int = 6
    ALERT_THRESHOLD_SCORE: int = 70
    
    # API Keys (use environment variables in production)
    NEWS_API_KEY: Optional[str] = None
    WEATHER_API_KEY: Optional[str] = None
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()

# ============================================================================
# FILE: data_generation/generate_suppliers.py
# ============================================================================

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import json

class SyntheticDataGenerator:
    """Generate realistic synthetic supplier data for testing"""
    
    def __init__(self, num_suppliers=50, seed=42):
        self.num_suppliers = num_suppliers
        np.random.seed(seed)
        random.seed(seed)
        
    def generate_suppliers(self):
        """Generate supplier master data"""
        
        supplier_types = ["Raw Material", "Component", "Sub-Assembly", "Service"]
        countries = ["USA", "China", "Germany", "Japan", "Mexico", "Taiwan", 
                    "South Korea", "Vietnam", "India", "Brazil"]
        
        suppliers = []
        
        for i in range(1, self.num_suppliers + 1):
            supplier_id = f"SUP{i:04d}"
            
            # Determine if critical supplier (20% chance)
            is_critical = random.random() < 0.2
            tier = random.choice([1, 1, 2, 2, 2, 3, 3, 4]) if not is_critical else 1
            
            # Single source risk (30% for tier 1)
            is_single_source = random.random() < (0.3 if tier == 1 else 0.1)
            
            # Annual spend based on tier
            spend_ranges = {1: (500000, 5000000), 2: (100000, 500000), 
                          3: (20000, 100000), 4: (5000, 20000)}
            annual_spend = random.uniform(*spend_ranges[tier])
            
            # Contract dates
            start_date = datetime.now() - timedelta(days=random.randint(365, 1825))
            contract_duration = random.choice([365, 730, 1095])
            end_date = start_date + timedelta(days=contract_duration)
            
            supplier = {
                "supplier_id": supplier_id,
                "name": f"{random.choice(['Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon', 'Sigma', 'Omega', 'Titan', 'Nova', 'Zenith'])} {random.choice(['Manufacturing', 'Industries', 'Solutions', 'Technologies', 'Corp', 'International', 'Group', 'Systems'])}",
                "supplier_type": random.choice(supplier_types),
                "tier_level": tier,
                "country": random.choice(countries),
                "region": self._get_region(random.choice(countries)),
                "annual_spend": round(annual_spend, 2),
                "contract_start_date": start_date.strftime("%Y-%m-%d"),
                "contract_end_date": end_date.strftime("%Y-%m-%d"),
                "payment_terms": random.choice(["Net 30", "Net 60", "Net 90", "2/10 Net 30"]),
                "is_single_source": is_single_source,
                "backup_supplier_id": None if is_single_source else f"SUP{random.randint(1, self.num_suppliers):04d}",
                "created_at": datetime.now().isoformat()
            }
            
            suppliers.append(supplier)
        
        return pd.DataFrame(suppliers)
    
    def _get_region(self, country):
        """Map country to region"""
        region_map = {
            "USA": "North America", "Mexico": "North America",
            "China": "Asia Pacific", "Japan": "Asia Pacific",
            "Taiwan": "Asia Pacific", "South Korea": "Asia Pacific",
            "Vietnam": "Asia Pacific", "India": "Asia Pacific",
            "Germany": "Europe",
            "Brazil": "Latin America"
        }
        return region_map.get(country, "Other")
    
    def generate_performance_metrics(self, suppliers_df):
        """Generate historical performance data"""
        
        metrics = []
        
        for _, supplier in suppliers_df.iterrows():
            # Generate 12 months of historical data
            for month in range(12):
                metric_date = datetime.now() - timedelta(days=30 * month)
                
                # Base performance influenced by tier
                tier = supplier['tier_level']
                base_otr = {1: 0.92, 2: 0.88, 3: 0.85, 4: 0.82}[tier]
                
                metric = {
                    "supplier_id": supplier['supplier_id'],
                    "metric_date": metric_date.strftime("%Y-%m-%d"),
                    "on_time_delivery_rate": round(
                        np.clip(base_otr + np.random.normal(0, 0.05), 0.7, 1.0), 3
                    ),
                    "average_lead_time_days": round(
                        random.uniform(7, 45) * (1.2 if tier > 2 else 1.0), 1
                    ),
                    "lead_time_variance_days": round(
                        random.uniform(0.5, 5) * (1.5 if tier > 2 else 1.0), 1
                    ),
                    "defect_rate": round(
                        random.uniform(0.0001, 0.005) * (2.0 if tier > 2 else 1.0), 6
                    ),
                    "quality_score": random.randint(75, 98),
                    "returned_shipments_count": random.randint(0, 5),
                    "average_response_time_hours": round(random.uniform(2, 48), 1),
                    "issue_resolution_days": round(random.uniform(1, 14), 1),
                    "price_variance": round(random.uniform(-5, 10), 2),
                    "total_spend": round(
                        supplier['annual_spend'] / 12 * random.uniform(0.8, 1.2), 2
                    )
                }
                
                metrics.append(metric)
        
        return pd.DataFrame(metrics)
    
    def generate_production_lines(self, num_lines=5):
        """Generate production line data"""
        
        lines = []
        
        for i in range(1, num_lines + 1):
            line = {
                "line_id": f"LINE_{i}",
                "line_name": f"Production Line {i} - {random.choice(['Assembly', 'Machining', 'Testing', 'Packaging', 'Integration'])}",
                "plant_location": random.choice(["Plant A - Texas", "Plant B - Ohio", "Plant C - California"]),
                "capacity_units_per_day": random.randint(100, 1000),
                "current_utilization": round(random.uniform(0.65, 0.95), 2),
                "downtime_cost_per_hour": random.randint(5000, 50000),
                "is_critical": i <= 2  # First 2 lines are critical
            }
            lines.append(line)
        
        return pd.DataFrame(lines)
    
    def generate_bom(self, suppliers_df, lines_df):
        """Generate Bill of Materials linking suppliers to production lines"""
        
        bom_entries = []
        
        # Each line has 5-15 components
        for _, line in lines_df.iterrows():
            num_components = random.randint(5, 15)
            
            # Select suppliers for this line (prefer tier 1 for critical lines)
            if line['is_critical']:
                available_suppliers = suppliers_df[suppliers_df['tier_level'] <= 2]
            else:
                available_suppliers = suppliers_df
            
            selected_suppliers = available_suppliers.sample(
                n=min(num_components, len(available_suppliers))
            )
            
            for idx, supplier in selected_suppliers.iterrows():
                bom_entry = {
                    "line_id": line['line_id'],
                    "component_id": f"COMP_{random.randint(1000, 9999)}",
                    "component_name": random.choice([
                        "Bearing Assembly", "Control Board", "Sensor Module",
                        "Power Supply", "Motor", "Valve", "Connector",
                        "Display Panel", "Bracket", "Fastener Kit"
                    ]),
                    "supplier_id": supplier['supplier_id'],
                    "quantity_per_unit": round(random.uniform(1, 10), 2),
                    "unit_of_measure": random.choice(["EA", "KG", "M", "L"]),
                    "lead_time_days": random.randint(7, 60),
                    "safety_stock_days": random.randint(5, 30),
                    "current_inventory_days": random.randint(10, 45),
                    "is_critical_component": random.random() < 0.3,
                    "substitution_available": random.random() < 0.4,
                    "alternate_supplier_id": random.choice(
                        [None, f"SUP{random.randint(1, len(suppliers_df)):04d}"]
                    )
                }
                bom_entries.append(bom_entry)
        
        return pd.DataFrame(bom_entries)
    
    def generate_risk_scores(self, suppliers_df):
        """Generate current risk scores for all suppliers"""
        
        scores = []
        
        for _, supplier in suppliers_df.iterrows():
            # Base risk influenced by tier and location
            tier_risk = {1: 20, 2: 30, 3: 40, 4: 50}[supplier['tier_level']]
            
            # Geographic risk modifiers
            geo_risk_modifier = {
                "North America": 0, "Europe": 5, 
                "Asia Pacific": 15, "Latin America": 10
            }[supplier['region']]
            
            # Financial risk (lower for tier 1)
            financial_risk = tier_risk + np.random.normal(0, 10)
            
            # Operational risk
            operational_risk = tier_risk + np.random.normal(0, 12)
            
            # Geopolitical risk
            geopolitical_risk = geo_risk_modifier + np.random.normal(10, 8)
            
            # Quality risk
            quality_risk = tier_risk * 0.8 + np.random.normal(0, 8)
            
            # Overall risk (weighted average)
            overall_risk = (
                financial_risk * 0.25 +
                operational_risk * 0.35 +
                geopolitical_risk * 0.20 +
                quality_risk * 0.20
            )
            
            # Clip to 0-100
            overall_risk = int(np.clip(overall_risk, 0, 100))
            
            # Risk level
            if overall_risk >= 80:
                risk_level = "CRITICAL"
            elif overall_risk >= 60:
                risk_level = "HIGH"
            elif overall_risk >= 40:
                risk_level = "MEDIUM"
            else:
                risk_level = "LOW"
            
            # Production impact (higher for tier 1 and single source)
            production_impact = 50 + (40 if supplier['tier_level'] == 1 else 0) + \
                              (30 if supplier['is_single_source'] else 0) + \
                              np.random.normal(0, 10)
            production_impact = int(np.clip(production_impact, 0, 100))
            
            score = {
                "supplier_id": supplier['supplier_id'],
                "assessment_date": datetime.now().isoformat(),
                "financial_risk_score": int(np.clip(financial_risk, 0, 100)),
                "operational_risk_score": int(np.clip(operational_risk, 0, 100)),
                "geopolitical_risk_score": int(np.clip(geopolitical_risk, 0, 100)),
                "quality_risk_score": int(np.clip(quality_risk, 0, 100)),
                "cybersecurity_risk_score": random.randint(20, 60),
                "overall_risk_score": overall_risk,
                "risk_level": risk_level,
                "production_impact_score": production_impact,
                "estimated_downtime_hours": round(random.uniform(0, 120), 1) if overall_risk > 60 else 0,
                "affected_production_lines": random.sample(
                    ["LINE_1", "LINE_2", "LINE_3", "LINE_4", "LINE_5"], 
                    k=random.randint(0, 3)
                ) if overall_risk > 50 else [],
                "confidence_level": round(random.uniform(0.75, 0.95), 2),
                "data_completeness": round(random.uniform(0.80, 1.0), 2),
                "last_audit_date": (datetime.now() - timedelta(days=random.randint(30, 365))).strftime("%Y-%m-%d")
            }
            
            scores.append(score)
        
        return pd.DataFrame(scores)
    
    def generate_all(self):
        """Generate complete synthetic dataset"""
        
        print("Generating suppliers...")
        suppliers = self.generate_suppliers()
        
        print("Generating performance metrics...")
        performance = self.generate_performance_metrics(suppliers)
        
        print("Generating production lines...")
        lines = self.generate_production_lines()
        
        print("Generating BOM...")
        bom = self.generate_bom(suppliers, lines)
        
        print("Generating risk scores...")
        risk_scores = self.generate_risk_scores(suppliers)
        
        return {
            "suppliers": suppliers,
            "performance_metrics": performance,
            "production_lines": lines,
            "bom": bom,
            "risk_scores": risk_scores
        }
    
    def save_to_csv(self, data_dict, output_dir="data"):
        """Save all datasets to CSV"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for name, df in data_dict.items():
            filepath = f"{output_dir}/{name}.csv"
            df.to_csv(filepath, index=False)
            print(f"✓ Saved {filepath} ({len(df)} rows)")
        
        print(f"\n✓ All data saved to {output_dir}/")

# Usage example
if __name__ == "__main__":
    generator = SyntheticDataGenerator(num_suppliers=50)
    data = generator.generate_all()
    generator.save_to_csv(data)
    
    # Print summary
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    for name, df in data.items():
        print(f"{name:25s}: {len(df):5d} rows")
    
    # Show risk distribution
    print("\n" + "="*60)
    print("RISK DISTRIBUTION")
    print("="*60)
    print(data['risk_scores']['risk_level'].value_counts())
    
    print("\n" + "="*60)
    print("TOP 10 HIGHEST RISK SUPPLIERS")
    print("="*60)
    top_risk = data['risk_scores'].nlargest(10, 'overall_risk_score')[
        ['supplier_id', 'risk_level', 'overall_risk_score', 'production_impact_score']
    ]
    print(top_risk.to_string(index=False))
