import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ComputationPanel } from "@/components/computation-panel";
import { MessageList } from "@/components/message-list";
import { TurnStream } from "@/components/turn-stream";
import { EFILING_PORTAL_URL, MarkdownAnswer } from "@/lib/markdown";
import type { ComputationSummary } from "@/lib/sse";

const complete: ComputationSummary = {
  tax_year: "2026-27",
  tax_before_payments: "93750",
  tax_paid: "150000",
  balance_due: null,
  refund: "56250",
  limitations: "",
  trace: "New regime\n- Tax before payments: 93750 [516]",
};

function panel(values: Partial<ComputationSummary>) {
  return renderToStaticMarkup(<ComputationPanel computation={{ ...complete, ...values }} />);
}

describe("calculator labels", () => {
  it("distinguishes a refund from a balance and from the pre-payment amount", () => {
    const rendered = panel({});
    expect(rendered).toContain("Tax before payments");
    expect(rendered).toContain("Tax already paid");
    expect(rendered).toContain("Refund");
    expect(rendered).toContain("₹56250");
    expect(rendered).not.toContain("Balance due");
    const settled = panel({ refund: null, balance_due: "0", tax_paid: "93750" });
    expect(settled).toContain("Balance due");
    expect(settled).toContain("₹0");
    expect(settled).not.toContain("Refund");
  });

  it("hides even a supplied net amount if the computation is partial", () => {
    const rendered = panel({ limitations: "This estimate excludes cess.", tax_paid: null });
    expect(rendered).toContain("excludes cess");
    expect(rendered).not.toContain("56250");
    expect(rendered).not.toContain("Tax already paid");
  });
});

it("keeps the verified part, official fallback and question after a reload", () => {
  const notice = "I couldn't verify the filing step. Check the e-Filing portal.";
  const claim = "A deduction can reduce taxable income [1].";
  const citations = [{ marker: 1, path: "22", quote: "deductions" }];
  const question = "Is the property rented out?";
  const live = renderToStaticMarkup(
    <TurnStream pending={null} streaming={false} stage={null} finalText={notice}
      events={[{ kind: "claim", type: "content", text: claim, id: 1, verified: true, citations }]}
      clarify={[question]} error={null} disclaimer={null} />,
  );
  const saved = renderToStaticMarkup(
    <MessageList messages={[{
      message_id: 1, content: [notice, claim].join("\n"), role: "assistant",
      structured: true, clarify_questions: [question], withheld: [], citations, trace: [], created_at: "",
    }]} />,
  );
  for (const html of [live, saved]) {
    expect(html).toContain("verify the filing step");
    expect(html).toContain(EFILING_PORTAL_URL);
    expect(html).toContain("reduce taxable income");
    expect(html).toContain("§22");
    expect(html).toContain(question);
  }
});

it("does not replay uncited portal steps saved by older versions", () => {
  const html = renderToStaticMarkup(
    <MarkdownAnswer content="Click the special button [guide]." citations={[]} />,
  );
  expect(html).not.toContain("special button");
  expect(html).toContain(EFILING_PORTAL_URL);
});

it("keeps verified lines but hides legacy totals and uncited denials", () => {
  const html = renderToStaticMarkup(
    <MarkdownAnswer
      content={"Annual value [1].\nYour tax payable is ₹56250 [calc].\nThe Act does not allow this."}
      citations={[{ marker: 1, path: "22", quote: "annual value" }]}
    />,
  );
  expect(html).toContain("Annual value");
  expect(html).not.toContain("56250");
  expect(html).not.toContain("does not allow this");
  expect(html).toContain("Income and Tax Estimator");
});

it("keeps current calculator output in saved chat", () => {
  const html = renderToStaticMarkup(
    <MessageList messages={[{
      message_id: 2, content: "Refund is ₹56250. [calc]", role: "assistant",
      structured: true, computation: complete, clarify_questions: [],
      withheld: [], citations: [], trace: [], created_at: "",
    }]} />,
  );
  expect(html).toContain("Refund is ₹56250");
  expect(html).not.toContain("earlier calculation");
});
