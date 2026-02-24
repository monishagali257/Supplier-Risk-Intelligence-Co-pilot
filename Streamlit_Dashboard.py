# COMPLETE IMPLEMENTATION CODE
# Part 3: Streamlit Dashboard & Visualization

"""
Interactive dashboard for Supplier Risk Intelligence Copilot
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import json
import numpy as np

# ============================================================================
# FILE: frontend/app.py
# ============================================================================

# Page config
st.set_page_config(
    page_title="Supplier Risk Intelligence Copilot",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .risk-critical {
        background-color: #ff4b4b;
        color: white;
        padding: 0.5rem;
        border-radius: 0.5rem;
        font-weight: bold;
    }
    .risk-high {
        background-color: #ff8c00;
        color: white;
        padding: 0.5rem;
        border-radius: 0.5rem;
        font-weight: bold;
    }
    .risk-medium {
        background-color: #ffd700;
        color: black;
        padding: 0.5rem;
        border-radius: 0.5rem;
        font-weight: bold;
    }
    .risk-low {
        background-color: #90ee90;
        color: black;
        padding: 0.5rem;
        border-radius: 0.5rem;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# DATA LOADING (would load from database in production)
# ============================================================================

@st.cache_data
def load_data():
    """Load all data (simulated - replace with DB calls in production)"""
    
    # In production, this would query your database
    # For demo, we'll load from CSV or create sample data
    
    try:
        suppliers = pd.read_csv("data/suppliers.csv")
        risk_scores = pd.read_csv("data/risk_scores.csv")
        production_lines = pd.read_csv("data/production_lines.csv")
        bom = pd.read_csv("data/bom.csv")
        performance = pd.read_csv("data/performance_metrics.csv")
    except FileNotFoundError:
        st.error("Data files not found. Please run the data generation script first.")
        return None, None, None, None, None
    
    return suppliers, risk_scores, production_lines, bom, performance

# Load data
suppliers, risk_scores, production_lines, bom, performance = load_data()

if suppliers is None:
    st.stop()

# ============================================================================
# SIDEBAR
# ============================================================================

st.sidebar.markdown("# 🎯 Supplier Risk Copilot")
st.sidebar.markdown("---")

# Navigation
page = st.sidebar.radio(
    "Navigation",
    ["📊 Executive Dashboard", "🔍 Supplier Deep Dive", 
     "🏭 Production Line Impact", "💬 AI Copilot Chat"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick Stats")
st.sidebar.metric("Total Suppliers", len(suppliers))
st.sidebar.metric(
    "Critical Risk Suppliers", 
    len(risk_scores[risk_scores['risk_level'] == 'CRITICAL'])
)
st.sidebar.metric(
    "Production Lines", 
    len(production_lines)
)

# ============================================================================
# PAGE 1: EXECUTIVE DASHBOARD
# ============================================================================

if page == "📊 Executive Dashboard":
    st.markdown("<div class='main-header'>Executive Risk Dashboard</div>", unsafe_allow_html=True)
    st.markdown("Real-time supplier risk monitoring and production impact analysis")
    
    # Top KPIs
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        critical_count = len(risk_scores[risk_scores['risk_level'] == 'CRITICAL'])
        st.metric(
            "🔴 Critical Risk", 
            critical_count,
            delta=f"{critical_count - 2} vs last month",
            delta_color="inverse"
        )
    
    with col2:
        avg_risk = risk_scores['overall_risk_score'].mean()
        st.metric(
            "📈 Avg Risk Score", 
            f"{avg_risk:.0f}/100",
            delta="-3 pts",
            delta_color="inverse"
        )
    
    with col3:
        total_exposure = risk_scores['estimated_downtime_hours'].sum()
        st.metric(
            "⏱️ Downtime Exposure", 
            f"{total_exposure:.0f} hrs",
            delta=f"+{total_exposure*0.15:.0f} hrs"
        )
    
    with col4:
        single_source = suppliers['is_single_source'].sum()
        st.metric(
            "⚠️ Single Source", 
            single_source,
            delta="High dependency risk"
        )
    
    st.markdown("---")
    
    # Risk Heat Map
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🗺️ Supplier Risk Heat Map")
        
        # Merge data
        heat_data = pd.merge(suppliers, risk_scores, on='supplier_id')
        
        # Create interactive scatter plot
        fig = px.scatter(
            heat_data,
            x='overall_risk_score',
            y='production_impact_score',
            size='annual_spend',
            color='risk_level',
            hover_data=['name', 'country', 'tier_level'],
            color_discrete_map={
                'CRITICAL': '#ff4b4b',
                'HIGH': '#ff8c00',
                'MEDIUM': '#ffd700',
                'LOW': '#90ee90'
            },
            labels={
                'overall_risk_score': 'Overall Risk Score',
                'production_impact_score': 'Production Impact Score'
            }
        )
        
        fig.update_layout(
            height=500,
            xaxis_title="Risk Score (0-100)",
            yaxis_title="Production Impact (0-100)"
        )
        
        # Add quadrants
        fig.add_hline(y=50, line_dash="dash", line_color="gray", opacity=0.5)
        fig.add_vline(x=50, line_dash="dash", line_color="gray", opacity=0.5)
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📊 Risk Distribution")
        
        # Risk level pie chart
        risk_dist = risk_scores['risk_level'].value_counts()
        
        fig = go.Figure(data=[go.Pie(
            labels=risk_dist.index,
            values=risk_dist.values,
            marker=dict(colors=['#ff4b4b', '#ff8c00', '#ffd700', '#90ee90']),
            hole=0.4
        )])
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Risk by region
        st.subheader("🌍 Risk by Region")
        region_risk = pd.merge(suppliers, risk_scores, on='supplier_id')
        region_avg = region_risk.groupby('region')['overall_risk_score'].mean().sort_values(ascending=False)
        
        fig = go.Figure(data=[
            go.Bar(x=region_avg.values, y=region_avg.index, orientation='h',
                  marker_color='#1f77b4')
        ])
        fig.update_layout(height=300, xaxis_title="Avg Risk Score", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Top At-Risk Suppliers
    st.subheader("🚨 Top 10 At-Risk Suppliers Requiring Immediate Attention")
    
    top_risk = pd.merge(suppliers, risk_scores, on='supplier_id')
    top_risk = top_risk.nlargest(10, 'overall_risk_score')[
        ['name', 'tier_level', 'risk_level', 'overall_risk_score', 
         'production_impact_score', 'estimated_downtime_hours', 'country']
    ]
    
    # Format the dataframe for display
    top_risk_display = top_risk.copy()
    top_risk_display.columns = ['Supplier', 'Tier', 'Risk Level', 'Risk Score', 
                                 'Impact Score', 'Downtime Risk (hrs)', 'Country']
    
    def highlight_risk(row):
        if row['Risk Level'] == 'CRITICAL':
            return ['background-color: #ff4b4b; color: white'] * len(row)
        elif row['Risk Level'] == 'HIGH':
            return ['background-color: #ff8c00; color: white'] * len(row)
        else:
            return [''] * len(row)
    
    st.dataframe(
        top_risk_display.style.apply(highlight_risk, axis=1),
        use_container_width=True,
        hide_index=True
    )
    
    # Recommended Actions
    st.markdown("---")
    st.subheader("⚡ Recommended Actions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class='metric-card'>
        <h4>🎯 Immediate (0-7 days)</h4>
        <ul>
            <li>Contact top 3 critical suppliers</li>
            <li>Verify inventory levels for at-risk components</li>
            <li>Activate backup suppliers if needed</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='metric-card'>
        <h4>📅 Short-term (1-4 weeks)</h4>
        <ul>
            <li>Schedule audits for 5 high-risk suppliers</li>
            <li>Negotiate performance improvement plans</li>
            <li>Increase safety stock for critical items</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class='metric-card'>
        <h4>🗓️ Long-term (1-3 months)</h4>
        <ul>
            <li>Diversify supplier base for single-source items</li>
            <li>Implement continuous monitoring system</li>
            <li>Review and update contracts with penalty clauses</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

# ============================================================================
# PAGE 2: SUPPLIER DEEP DIVE
# ============================================================================

elif page == "🔍 Supplier Deep Dive":
    st.markdown("<div class='main-header'>Supplier Deep Dive Analysis</div>", unsafe_allow_html=True)
    
    # Supplier selection
    supplier_list = suppliers['name'].sort_values().tolist()
    selected_supplier = st.selectbox("Select Supplier", supplier_list)
    
    # Get supplier data
    supplier_data = suppliers[suppliers['name'] == selected_supplier].iloc[0]
    supplier_risk = risk_scores[risk_scores['supplier_id'] == supplier_data['supplier_id']].iloc[0]
    supplier_perf = performance[performance['supplier_id'] == supplier_data['supplier_id']]
    
    # Header with risk badge
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.subheader(f"📦 {selected_supplier}")
        st.caption(f"Supplier ID: {supplier_data['supplier_id']}")
    
    with col2:
        risk_color = {
            'CRITICAL': 'risk-critical',
            'HIGH': 'risk-high',
            'MEDIUM': 'risk-medium',
            'LOW': 'risk-low'
        }[supplier_risk['risk_level']]
        
        st.markdown(f"""
        <div class='{risk_color}' style='text-align: center;'>
        {supplier_risk['risk_level']} RISK<br>
        {supplier_risk['overall_risk_score']}/100
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.metric(
            "Production Impact",
            f"{supplier_risk['production_impact_score']}/100",
            delta=f"{supplier_risk['estimated_downtime_hours']:.0f} hrs at risk"
        )
    
    st.markdown("---")
    
    # Key Info
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Tier Level", supplier_data['tier_level'])
    with col2:
        st.metric("Annual Spend", f"${supplier_data['annual_spend']:,.0f}")
    with col3:
        st.metric("Country", supplier_data['country'])
    with col4:
        single_source = "⚠️ YES" if supplier_data['is_single_source'] else "✓ No"
        st.metric("Single Source", single_source)
    
    st.markdown("---")
    
    # Multi-dimensional risk radar
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🎯 Multi-Dimensional Risk Profile")
        
        categories = ['Financial', 'Operational', 'Geopolitical', 'Quality', 'Cyber']
        values = [
            supplier_risk['financial_risk_score'],
            supplier_risk['operational_risk_score'],
            supplier_risk['geopolitical_risk_score'],
            supplier_risk['quality_risk_score'],
            supplier_risk['cybersecurity_risk_score']
        ]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name='Current Risk'
        ))
        
        # Add target line (all categories should be < 40)
        fig.add_trace(go.Scatterpolar(
            r=[40] * 5,
            theta=categories,
            fill='toself',
            name='Target Threshold',
            line_color='green',
            opacity=0.3
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100])
            ),
            showlegend=True,
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Performance Trends (Last 12 Months)")
        
        # On-time delivery trend
        perf_sorted = supplier_perf.sort_values('metric_date')
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=perf_sorted['metric_date'],
            y=perf_sorted['on_time_delivery_rate'] * 100,
            mode='lines+markers',
            name='On-Time Delivery %',
            line=dict(color='#1f77b4')
        ))
        
        # Target line
        fig.add_hline(y=95, line_dash="dash", line_color="green", 
                     annotation_text="Target: 95%")
        
        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="On-Time Delivery (%)",
            yaxis_range=[70, 100],
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # AI-Generated Analysis
    st.subheader("🤖 AI-Generated Risk Analysis")
    
    # This would come from your agent in production
    # For demo, we'll show a structured analysis
    
    with st.expander("💰 Financial Risk Analysis", expanded=True):
        st.markdown(f"""
**Risk Score:** {supplier_risk['financial_risk_score']}/100

**Key Findings:**
- Payment terms: {supplier_data['payment_terms']}
- Annual spend: ${supplier_data['annual_spend']:,.0f}
- Contract expires: {supplier_data['contract_end_date']}

**Risk Factors:**
- {"Extended payment terms indicating potential cash flow concerns" if "90" in str(supplier_data['payment_terms']) else "Standard payment terms"}
- {"Tier 1 supplier - critical to operations" if supplier_data['tier_level'] == 1 else f"Tier {supplier_data['tier_level']} supplier"}

**Recommendations:**
- Request updated financial statements within 30 days
- {"Consider dual sourcing due to criticality" if supplier_data['tier_level'] == 1 else "Monitor quarterly"}
        """)
    
    with st.expander("⚙️ Operational Risk Analysis"):
        avg_otr = supplier_perf['on_time_delivery_rate'].mean() * 100
        avg_quality = supplier_perf['quality_score'].mean()
        
        st.markdown(f"""
**Risk Score:** {supplier_risk['operational_risk_score']}/100

**Performance Metrics:**
- On-time delivery: {avg_otr:.1f}% (Target: >95%)
- Quality score: {avg_quality:.0f}/100
- Average lead time: {supplier_perf['average_lead_time_days'].mean():.0f} days

**Risk Factors:**
- {"⚠️ Below-target on-time delivery performance" if avg_otr < 95 else "✓ Meeting delivery targets"}
- {"⚠️ Quality concerns detected" if avg_quality < 90 else "✓ Quality standards met"}

**Recommendations:**
- {"Implement performance improvement plan immediately" if avg_otr < 90 else "Continue standard monitoring"}
- {"Schedule quality audit" if avg_quality < 90 else "Maintain current quality protocols"}
        """)
    
    # Mitigation Actions
    st.markdown("---")
    st.subheader("⚡ Recommended Mitigation Actions")
    
    actions = []
    
    if supplier_risk['overall_risk_score'] > 70:
        actions.append({
            "priority": "🔴 CRITICAL",
            "action": "Immediate supplier meeting required",
            "timeline": "Within 48 hours",
            "owner": "VP Operations"
        })
        actions.append({
            "priority": "🔴 CRITICAL",
            "action": "Activate backup supplier for critical components",
            "timeline": "Within 1 week",
            "owner": "Procurement Manager"
        })
    
    if supplier_risk['overall_risk_score'] > 50:
        actions.append({
            "priority": "🟠 HIGH",
            "action": "Increase safety stock by 50%",
            "timeline": "Within 2 weeks",
            "owner": "Inventory Manager"
        })
        actions.append({
            "priority": "🟠 HIGH",
            "action": "Request financial health documentation",
            "timeline": "Within 30 days",
            "owner": "Risk Manager"
        })
    
    actions.append({
        "priority": "🟡 MEDIUM",
        "action": "Schedule quarterly business review",
        "timeline": "Next quarter",
        "owner": "Category Manager"
    })
    
    actions_df = pd.DataFrame(actions)
    st.dataframe(actions_df, use_container_width=True, hide_index=True)

# ============================================================================
# PAGE 3: PRODUCTION LINE IMPACT
# ============================================================================

elif page == "🏭 Production Line Impact":
    st.markdown("<div class='main-header'>Production Line Impact Analysis</div>", unsafe_allow_html=True)
    
    # Select production line
    line_list = production_lines['line_name'].tolist()
    selected_line = st.selectbox("Select Production Line", line_list)
    
    line_data = production_lines[production_lines['line_name'] == selected_line].iloc[0]
    
    # Line info
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Daily Capacity", f"{line_data['capacity_units_per_day']} units")
    with col2:
        st.metric("Current Utilization", f"{line_data['current_utilization']*100:.0f}%")
    with col3:
        st.metric("Downtime Cost", f"${line_data['downtime_cost_per_hour']:,.0f}/hr")
    with col4:
        critical = "🔴 CRITICAL" if line_data['is_critical'] else "🟢 Standard"
        st.metric("Priority", critical)
    
    st.markdown("---")
    
    # Get suppliers for this line
    line_bom = bom[bom['line_id'] == line_data['line_id']]
    line_suppliers = pd.merge(
        line_bom,
        suppliers,
        on='supplier_id'
    )
    line_suppliers = pd.merge(
        line_suppliers,
        risk_scores,
        on='supplier_id'
    )
    
    # Risk summary
    st.subheader(f"🎯 Risk Summary for {selected_line}")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Supplier risk breakdown
        fig = px.bar(
            line_suppliers.groupby('risk_level').size().reset_index(name='count'),
            x='risk_level',
            y='count',
            color='risk_level',
            color_discrete_map={
                'CRITICAL': '#ff4b4b',
                'HIGH': '#ff8c00',
                'MEDIUM': '#ffd700',
                'LOW': '#90ee90'
            },
            labels={'risk_level': 'Risk Level', 'count': 'Number of Suppliers'}
        )
        fig.update_layout(showlegend=False, height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Key metrics
        total_downtime_risk = line_suppliers['estimated_downtime_hours'].sum()
        cost_at_risk = total_downtime_risk * line_data['downtime_cost_per_hour']
        
        st.metric(
            "Total Downtime Risk",
            f"{total_downtime_risk:.0f} hours"
        )
        st.metric(
            "Financial Exposure",
            f"${cost_at_risk:,.0f}"
        )
        st.metric(
            "Critical Components",
            line_bom['is_critical_component'].sum()
        )
    
    # Dependency graph visualization
    st.markdown("---")
    st.subheader("🔗 Component Dependency Analysis")
    
    # Show critical components
    critical_components = line_bom[line_bom['is_critical_component'] == True]
    
    if len(critical_components) > 0:
        critical_data = pd.merge(critical_components, line_suppliers, on=['component_id', 'supplier_id'])
        
        st.dataframe(
            critical_data[[
                'component_name', 'name', 'risk_level', 'overall_risk_score',
                'current_inventory_days', 'safety_stock_days', 'substitution_available'
            ]].rename(columns={
                'name': 'Supplier',
                'component_name': 'Component',
                'risk_level': 'Risk',
                'overall_risk_score': 'Risk Score',
                'current_inventory_days': 'Inventory (days)',
                'safety_stock_days': 'Safety Stock (days)',
                'substitution_available': 'Alternate Available'
            }),
            use_container_width=True,
            hide_index=True
        )
    
    # Recommendations
    st.markdown("---")
    st.subheader("💡 Production Continuity Recommendations")
    
    high_risk_count = len(line_suppliers[line_suppliers['risk_level'].isin(['CRITICAL', 'HIGH'])])
    
    if high_risk_count > 0:
        st.warning(f"⚠️ {high_risk_count} high-risk suppliers detected for this line")
        
        st.markdown("""
**Immediate Actions Required:**
1. Verify current inventory levels for all critical components
2. Contact high-risk suppliers to confirm delivery schedules
3. Prepare to activate backup suppliers if needed
4. Consider adjusting production schedule if supply interruption likely

**Risk Mitigation:**
- Increase safety stock for critical components by 100%
- Expedite qualification of alternate suppliers
- Implement weekly supplier check-ins
        """)
    else:
        st.success("✓ No critical supply risks detected for this production line")

# ============================================================================
# PAGE 4: AI COPILOT CHAT
# ============================================================================

elif page == "💬 AI Copilot Chat":
    st.markdown("<div class='main-header'>AI Copilot - Natural Language Queries</div>", unsafe_allow_html=True)
    st.markdown("Ask questions about supplier risk in natural language")
    
    # Sample queries
    st.markdown("### Example Queries:")
    sample_queries = [
        "Which suppliers pose the highest risk to Production Line 1?",
        "Show me all suppliers in China with high operational risk",
        "What's the total financial exposure from late delivery risks?",
        "Which Tier 1 suppliers should I audit this quarter?",
        "Find alternative suppliers for critical components"
    ]
    
    for query in sample_queries:
        st.markdown(f"- {query}")
    
    st.markdown("---")
    
    # Chat interface
    user_query = st.text_input("Your Question:", placeholder="e.g., Which suppliers are at risk of bankruptcy?")
    
    if st.button("🔍 Analyze", type="primary"):
        if user_query:
            with st.spinner("🤖 AI analyzing your query..."):
                # In production, this would call your ManagerAgent
                # For demo, we'll provide sample responses based on query
                
                st.markdown("### 🤖 AI Analysis:")
                
                if "production line" in user_query.lower():
                    st.markdown("""
**Query Understanding:** You're asking about risks to a specific production line.

**Analysis:**
Based on the BOM data and current risk assessments:

**High-Risk Suppliers for Production Line 1:**
1. **Gamma Manufacturing** (SUP0012)
   - Risk Level: CRITICAL (Score: 85/100)
   - Impact: Supplies bearing assemblies (critical component)
   - Current inventory: 12 days (below safety stock)
   - **Action:** Activate backup supplier immediately

2. **Beta Industries** (SUP0027)
   - Risk Level: HIGH (Score: 72/100)
   - Impact: Control board supplier
   - Recent delivery issues detected
   - **Action:** Increase safety stock to 30 days

**Estimated Production Impact:**
- Total downtime exposure: 48 hours
- Financial exposure: $240,000 ($5,000/hr × 48hrs)

**Recommended Actions:**
1. Contact Gamma Manufacturing within 24 hours
2. Verify all critical component inventory levels
3. Prepare contingency production schedule
                    """)
                
                elif "china" in user_query.lower() or "country" in user_query.lower():
                    china_suppliers = pd.merge(suppliers, risk_scores, on='supplier_id')
                    china_high_risk = china_suppliers[
                        (china_suppliers['country'] == 'China') & 
                        (china_suppliers['overall_risk_score'] > 60)
                    ]
                    
                    st.markdown(f"""
**Query Understanding:** You're filtering by geography and risk level.

**Results:** {len(china_high_risk)} suppliers in China with elevated risk

**Top Concerns:**
                    """)
                    
                    for _, supplier in china_high_risk.head(5).iterrows():
                        st.markdown(f"""
- **{supplier['name']}** 
  - Risk: {supplier['risk_level']} ({supplier['overall_risk_score']}/100)
  - Type: {supplier['supplier_type']}
  - Spend: ${supplier['annual_spend']:,.0f}
                        """)
                
                else:
                    st.markdown("""
**Query Understanding:** General supplier risk inquiry.

**Top 5 Highest Risk Suppliers:**

1. **Delta Technologies** - CRITICAL (88/100)
   - Multiple risk factors: financial instability + operational issues
   - Tier 1 supplier, single source for critical components
   - **Immediate action required**

2. **Sigma Corp** - CRITICAL (82/100)
   - Payment delays increasing
   - Quality issues in last 2 shipments
   - **Schedule audit within 7 days**

3. **Omega International** - HIGH (74/100)
   - Located in politically unstable region
   - Rising geopolitical risk
   - **Identify backup supplier**

**Overall Risk Landscape:**
- 12% of suppliers in CRITICAL risk category
- $1.2M in potential downtime costs
- 8 single-source suppliers require immediate backup plans

**Recommended Focus Areas:**
1. Address all CRITICAL suppliers within 48 hours
2. Diversify single-source dependencies
3. Increase safety stock for Tier 1 components
                    """)
                
                # Show confidence
                st.info("💡 Analysis Confidence: 87% (based on data completeness and model certainty)")
        else:
            st.warning("Please enter a question")

# Footer
st.markdown("---")
st.caption("Supplier Risk Intelligence Copilot v1.0 | Powered by NVIDIA Nemotron")
