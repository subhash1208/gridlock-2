import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold transition-colors",
  {
    variants: {
      variant: {
        default: "bg-accent/20 text-accent border border-accent/30",
        high: "bg-red-500/20 text-red-400 border border-red-500/30",
        medium: "bg-amber-500/20 text-amber-400 border border-amber-500/30",
        low: "bg-green-500/20 text-green-400 border border-green-500/30",
        outline: "border border-white/20 text-slate-300",
        increasing: "bg-red-500/15 text-red-400 border border-red-500/25",
        decreasing: "bg-green-500/15 text-green-400 border border-green-500/25",
        stable: "bg-blue-500/15 text-blue-400 border border-blue-500/25",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  },
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof badgeVariants> {}

function Badge({ className, variant, ...props }: BadgeProps) {
  return <div className={cn(badgeVariants({ variant }), className)} {...props} />;
}

export { Badge, badgeVariants };
