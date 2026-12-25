import { parseComputationTrace } from "@/lib/computation";
import type { ComputationSummary } from "@/lib/sse";
import { cn } from "@/lib/utils";

export function ComputationPanel({ computation }: { computation: ComputationSummary | null }) {
  // Older API responses only labelled a pre-payment amount as "payable".
  if (!computation?.tax_before_payments) return null;
  const totals = [
    ["Tax before payments", computation.tax_before_payments],
    ["Tax already paid", computation.tax_paid],
    ["Balance due", computation.limitations ? null : computation.balance_due],
    ["Refund", computation.limitations ? null : computation.refund],
  ];
  const rows = parseComputationTrace(computation.trace);

  return (
    <section className="border-b border-border p-4">
      <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">
        New regime {computation.limitations ? "estimate" : "calculation"}
      </h2>
      <p className="mt-1 text-sm text-muted-foreground">Tax year {computation.tax_year}</p>
      {computation.limitations && (
        <p className="my-3 rounded-md border border-border bg-muted p-3 text-sm">
          {computation.limitations}
        </p>
      )}
      <dl className="mt-3 space-y-1.5 text-sm">
        {totals.map(([label, amount]) => amount != null && (
          <div key={label} className="flex flex-wrap items-baseline justify-between gap-1">
            <dt>{label}</dt>
            <dd className="font-tabular font-medium">₹{amount}</dd>
          </div>
        ))}
      </dl>
      <table className="mt-3 w-full border-collapse text-sm">
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className={cn(row.isHeader && "border-t border-border")}>
              <td
                colSpan={row.isHeader || !row.citation ? 2 : 1}
                className={cn(
                  "py-1 pr-2 align-top",
                  row.isHeader ? "pt-3 font-medium text-foreground" : "text-foreground",
                )}
              >
                {row.text}
              </td>
              {!row.isHeader && row.citation && (
                <td className="py-1 text-right align-top">
                  <span className="rounded-sm border border-seal/30 px-1.5 py-0.5 font-serif text-xs text-seal whitespace-nowrap">
                    {row.citation}
                  </span>
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
