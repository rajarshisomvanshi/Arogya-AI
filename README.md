# Aarogya Morning - Policy Sandbox

A comprehensive health policy simulation platform featuring a React frontend and FastAPI backend for analyzing insurance policy adoption using machine learning and genetic algorithms.

## Overview

This project simulates health insurance policy adoption in India using:
- **Machine Learning**: RandomForest regression trained on historical policy data
- **Genetic Algorithms**: Optimization of policy parameters for maximum reach and efficiency
- **Long-term Simulation**: Multi-year adoption trajectories considering socio-economic factors
- **Statewise Analysis**: Geographic breakdown of policy reach and effectiveness

## Features

### Frontend (React)
- Interactive policy input form with validation
- Real-time simulation results visualization
- Adoption trajectory charts over time
- Statewise reach maps and comparisons
- Policy optimization recommendations

### Backend (FastAPI)
- RESTful API for policy simulations
- Genetic algorithm-based policy optimization
- Agent-based modeling for adoption simulation
- State-specific socio-economic parameters
- Comprehensive logging and error handling

## Tech Stack

- **Frontend**: React 19, Material-UI, MUI X Charts
- **Backend**: FastAPI, Python 3.8+, scikit-learn, pandas, numpy
- **ML**: RandomForest Regressor, Genetic Algorithms
- **Data**: CSV-based agent and policy datasets
- **Deployment**: Docker-ready, GitHub Actions CI/CD

## Quick Start

### Prerequisites
- Node.js (v14+)
- Python 3.8+
- Git

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/rajarshisomvanshi/aarogya-morning.git
   cd aarogya-morning
   ```

2. **Setup Backend:**
   ```bash
   cd server
   pip install -r requirements.txt
   python main.py
   ```
   API will be available at http://localhost:8000

3. **Setup Frontend (in new terminal):**
   ```bash
   cd policy-sandbox-ui
   npm install
   npm start
   ```
   App will be available at http://localhost:3000

## Project Structure

```
aarogya-morning/
├── policy-sandbox-ui/          # React frontend
│   ├── src/
│   │   ├── App.js             # Main app component
│   │   ├── PolicyForm.js      # Policy input form
│   │   ├── ResultsPanel.js    # Results visualization
│   │   └── ...
│   ├── public/
│   └── package.json
├── server/                     # FastAPI backend
│   ├── main.py                # Main API application
│   ├── fetch.js               # Data fetching utilities
│   ├── policy3.csv            # Historical policy data
│   ├── agents_50000_balanced.csv  # Agent population data
│   └── ...
├── .gitignore
└── README.md
```

## API Endpoints

### POST /simulate
Simulates policy adoption for given parameters.

**Request Body:**
```json
{
  "policy": {
    "Provider Type": 1,
    "Target Group": 0,
    "Monthly Premium": 500,
    "Annual Premium": 6000,
    "Coverage Amount": 500000,
    "Hospital Network Size": 500,
    "Claim Ratio": 80,
    "Exclusions": 0,
    "Budget": 1000000,
    "Statewise Spread": 1
  }
}
```

**Response:**
```json
{
  "meta": {...},
  "top_policies": [...],
  "trajectories": {...},
  "statewise_reach_final_year": {...},
  "shift_vs_base": {...}
}
```

## Data Sources

- **Policy Data**: Historical health insurance policies with reach metrics
- **Agent Data**: 50,000 synthetic Indian citizens with socio-economic attributes
- **State Parameters**: Pollution, sanitation, obesity, mental health statistics

## Simulation Pipeline

1. **Model Training**: RandomForest on historical policy data
2. **GA Optimization**: Generate 200 policy variants around base policy
3. **Pareto Front**: Identify optimal policies balancing reach vs budget
4. **Long-term Simulation**: 5-year adoption trajectories
5. **Statewise Analysis**: Geographic reach breakdown
6. **Comparative Analysis**: Performance vs baseline policy

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

MIT License - see LICENSE file for details.

## Contact

For questions or contributions, please open an issue on GitHub.
