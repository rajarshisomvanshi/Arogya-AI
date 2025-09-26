  // Inside a handleSubmit function
  const handleSubmit = async (e) => {
    e.preventDefault();

    const formData = new FormData(e.target);
    const policy_lines = {
      Provider_Type: parseInt(formData.get("providerType")),
      Target_Group: parseInt(formData.get("targetGroup")),
      Monthly_Premium: parseFloat(formData.get("monthlyPremium")),
      Annual_Premium: parseFloat(formData.get("annualPremium")),
      Coverage_Amount: parseFloat(formData.get("coverageAmount")),
      Hospital_Network_Size: parseInt(formData.get("hospitalNetworkSize")),
      Claim_Ratio: parseInt(formData.get("claimRatio")),
      Exclusions: parseInt(formData.get("exclusions")),
      Budget: parseFloat(formData.get("budget")),
      Statewise_Spread: parseInt(formData.get("statewiseSpread"))
    };

    const response = await fetch("http://localhost:8000/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ policy_lines })  // ✅ exactly what the backend expects
    });

    const result = await response.json();
    console.log(result);  // Now ready to use for graphs
  };
