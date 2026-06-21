// @ts-nocheck
/**
 * AI chat route — simple JSON response. Client handles all animation.
 */

function getMockResponse(message: string): string {
  const msg = message.toLowerCase().trim();

  if (msg.includes("what is this") || msg.includes("what does this app") || msg.includes("about this app") || msg.includes("what is namma"))
    return "This is Namma Traffic Lens — a parking congestion intelligence platform for Bengaluru. It analyzes 289,839 parking violations across 54 police station zones (Nov 2023 - May 2024) to identify hotspots, predict violations, and recommend optimal officer deployment.";

  if (msg.includes("circle") || msg.includes("dots on the map") || msg.includes("what are those") || msg.includes("markers"))
    return "The circles on the map represent HDBSCAN-detected hotspot clusters. Size = violation count (bigger = more). Color = warm gradient yellow → orange → red. There are 138 clusters total. Click any circle for details.";

  if (msg.includes("heatmap") || msg.includes("glow") || msg.includes("orange glow") || msg.includes("background color"))
    return "The orange/red glow is a HeatmapLayer showing violation DENSITY as a continuous gradient. Brighter areas = more concentrated violations. It uses YlOrRd color ramp.";

  if (msg.includes("hexagon") || msg.includes("3d") || msg.includes("hex"))
    return "3D hexagons appear at zoom 13+. They show H3 spatial cells (~175m each). Height = violation count (log scale). They give block-level precision for identifying problem intersections.";

  if (msg.includes("pulse") || msg.includes("pulsing") || msg.includes("animated") || msg.includes("sonar") || msg.includes("ring"))
    return "Pulsing sonar rings highlight the TOP 5 hotspot clusters — Upparpet, Shivajinagar, Malleshwaram, HSR Layout, and Bellandur. These need the most urgent enforcement.";

  if (msg.includes("arc") || msg.includes("lines") || msg.includes("curved lines") || msg.includes("flow"))
    return "Curved arcs connect top-7 hotspot zones to Police HQ. They show enforcement flow — which zones are farthest from HQ. Visible at city-level zoom only.";

  if (msg.includes("legend") || msg.includes("color meaning") || msg.includes("what do colors mean"))
    return "Legend: Yellow = 50-500 violations, Orange = 500-5000, Red = 5000+. Top 3 zones (Upparpet 33,976 / Shivajinagar 24,148 / Malleshwaram 20,101) always appear red.";

  if (msg.includes("analytics tab") || msg.includes("charts") || msg.includes("second tab"))
    return "Analytics tab has 8 interactive panels: Hour×Day heatmap, Zone bars, Trend chart, Predictions, Cluster table, Corridors, Offenders, Causal events. Click any element to cross-filter.";

  if (msg.includes("deploy tab") || msg.includes("third tab") || msg.includes("deployment"))
    return "Deploy tab shows: Officer recommendations (top 5 zones + shift times), Patrol routing (Gantt timeline), What-If Simulation (slide reduction % to see savings).";

  if (msg.includes("kpi") || msg.includes("numbers at top") || msg.includes("cards") || msg.includes("stat"))
    return "KPI bar: Total Violations (2,89,839), Congestion Impact (₹14.5 Cr), Peak Hour (10-11 AM), Worst Zone (Upparpet 33,976).";

  if (msg.includes("what if") || msg.includes("simulation") || msg.includes("simulate"))
    return "What-If Simulation: select a zone, set reduction %. Upparpet 50% reduction saves ₹1.15 Cr/month. Uses road capacity model + propagation estimation.";

  if (msg.includes("how does it work") || msg.includes("algorithm") || msg.includes("methodology"))
    return "4-step pipeline: (1) Clean 298K records + H3 cells, (2) HDBSCAN clustering → 138 hotspots, (3) CIS scoring (freq 0.30 + severity 0.10 + peak 0.25 + centrality 0.10 + congestion 0.25), (4) LightGBM predictions (R²=0.94) + DiD causal analysis + NetworkX corridors.";

  if (msg.includes("tech") || msg.includes("built with") || msg.includes("stack"))
    return "Frontend: React 19 + Next.js 16 + Deck.gl 9 + MapLibre + Recharts + Tailwind 4 + Zustand. Backend: FastAPI + DuckDB + HDBSCAN + LightGBM + NetworkX. 28 endpoints, 12 ML modules.";

  if (msg.includes("worst") || msg.includes("top zone") || msg.includes("highest") || msg.includes("most violation"))
    return "Top 5: (1) Upparpet 33,976, (2) Shivajinagar 24,148, (3) Malleshwaram 20,101, (4) V.V.Puram 18,924, (5) HSR Layout 15,632. Together = 39% of all violations.";

  if (msg.includes("predict") || msg.includes("tomorrow") || msg.includes("forecast"))
    return "Tomorrow's forecast: Shivajinagar 360, Upparpet 351, HAL Old Airport 306, Malleshwaram 278, V.V.Puram 264. Peak 10-11 AM. LightGBM R²=0.94 daily.";

  if (msg.includes("corridor") || msg.includes("chain") || msg.includes("connected"))
    return "5 corridors: (1) Upparpet→V.V.Puram (16 zones, ₹2,354K/day), (2) Shivajinagar→Malleswaram (12 zones), (3) Koramangala→HSR (8), (4) Bellandur→Whitefield (7), (5) Jayanagar→JP Nagar (6).";

  if (msg.includes("offender") || msg.includes("repeat") || msg.includes("vehicle"))
    return "3,000 repeat offenders (5+ violations, 8.1% of total). Top: FKN00GL4424 (50 violations). Patterns: 65% fixed_spot, 22% multi_zone, 13% commuter.";

  if (msg.includes("deploy") || msg.includes("officer") || msg.includes("patrol") || msg.includes("where to send"))
    return "Optimal: 5 officers — Upparpet 8-10AM, Shivajinagar 10-12PM, Malleshwaram 12-2PM, V.V.Puram 2-4PM, HSR 4-6PM. Covers 75% congestion cost, ₹1,049K/day savings.";

  if (msg.includes("peak") || msg.includes("busiest") || msg.includes("when") || msg.includes("time"))
    return "Peak: 10-11 AM weekdays. Secondary: 5-6 PM. Tuesday worst (18% above avg). Weekends 40% lower. Night <2%.";

  if (msg.includes("cost") || msg.includes("impact") || msg.includes("economic") || msg.includes("crore"))
    return "Total: ₹14.5 Crore. Upparpet alone ₹2.3 Cr/month. Each violation blocks 45min, affects 340 vehicles. ROI: ₹1 enforcement saves ₹8.5 in congestion.";

  if (msg.includes("displacement") || msg.includes("spillover"))
    return "Enforcement displacement: Upparpet → 18% shifts to Shivajinagar/Cottonpet. 15% to immediate neighbors, 5% to second-ring. Coordinated multi-zone enforcement minimizes this.";

  if (msg.includes("causal") || msg.includes("effectiveness") || msg.includes("did it work"))
    return "DiD analysis: Malleshwaram 31% reduction (p<0.01), Shivajinagar 22%. 3 events in smaller zones showed no effect — likely displacement.";

  if (msg.includes("cluster") || msg.includes("hdbscan") || msg.includes("how many hotspot"))
    return "138 HDBSCAN clusters from 2,516 H3 cells (res 9). min_cluster_size=5, min_samples=3. 86% in clusters, 14% noise.";

  if (msg.includes("violation type") || msg.includes("kind of violation") || msg.includes("type"))
    return "Types: WRONG PARKING 72%, NO PARKING 18%, NEAR CROSSING 7%, MAIN ROAD 3%. 'Main Road' has highest severity despite low count.";

  if (msg.includes("upparpet"))
    return "Upparpet: #1 with 33,976 violations. Peak Tuesdays 9-11AM. Arterial road, congestion ratio 0.89 (near saturation). CIS 0.69 (highest). Recommend 2 officers 8-12AM.";

  if (msg.includes("shivajinagar"))
    return "Shivajinagar: #2 with 24,148. Commercial hub (Russell Market). Peak Tue-Thu 10AM-1PM. CIS 0.63. High displacement risk. Best fix: enforcement + physical barriers.";

  if (msg.includes("malleshwaram") || msg.includes("malleswaram"))
    return "Malleshwaram: #3 with 20,101. Mixed residential-commercial. Peak Saturdays 11AM-2PM. Only zone where weekend > weekday. Week 12 enforcement got 31% sustained drop.";

  if (msg.includes("hi") || msg.includes("hello") || msg.includes("hey") || msg.length < 5)
    return "Hello! I'm Namma Medha. Ask me about violation hotspots, zone stats, predictions, corridors, patrol deployment, or any element you see on the dashboard.";

  if (msg.includes("thank") || msg.includes("great") || msg.includes("nice"))
    return "You're welcome! Ask me anything else about zones, methodology, or dashboard elements.";

  if (msg.includes("help") || msg.includes("what can you"))
    return "I can help with: zone analysis, predictions, deployment, economics, corridors, UI explanation ('what are those circles?'), methodology. Ask anything!";

  return "Across 289,839 records in 54 zones: Upparpet (33,976), Shivajinagar (24,148), Malleshwaram (20,101) = 27% of violations. Peak: Tuesdays 10-11 AM. Total cost: ₹14.5 Crore. What would you like to know?";
}

export async function POST(req: Request): Promise<Response> {
  const { messages } = await req.json();
  const lastMessage = messages[messages.length - 1];
  const userText: string =
    lastMessage?.parts?.filter((p: any) => p.type === "text").map((p: any) => p.text).join("") ||
    lastMessage?.content ||
    lastMessage?.text ||
    "";

  const reply = getMockResponse(userText);
  return Response.json({ reply });
}
