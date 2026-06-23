export async function POST(): Promise<Response> {
  return Response.json({ reply: "Please use the streaming endpoint." });
}
