import React, { createContext, useContext } from "react";
import type { ReactNode } from "react";
import { X } from "lucide-react";
import { cn } from "@/lib/utils";

interface SheetContextType {
  onOpenChange?: (open: boolean) => void;
}

const SheetContext = createContext<SheetContextType>({});

interface SheetProps {
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  children: ReactNode;
}

export function Sheet({ open, onOpenChange, children }: SheetProps) {
  if (!open) return null;

  return (
    <SheetContext.Provider value={{ onOpenChange }}>
      {children}
    </SheetContext.Provider>
  );
}

interface SheetContentProps {
  children: ReactNode;
  className?: string;
  side?: "left" | "right" | "top" | "bottom";
}

export function SheetContent({
  children,
  className,
  side = "right",
}: SheetContentProps) {
  const { onOpenChange } = useContext(SheetContext);

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/40"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) {
          onOpenChange?.(false);
        }
      }}
    >
      <aside
        className={cn(
          "h-full w-full max-w-xl overflow-y-auto border-l bg-background p-6 shadow-xl",
          side === "left" && "order-first border-l-0 border-r",
          side === "top" && "h-auto max-h-[80vh] w-full",
          side === "bottom" && "mt-auto h-auto max-h-[80vh] w-full",
          className,
        )}
      >
        <button
          className="float-right rounded-md p-2 text-muted-foreground hover:bg-muted"
          onClick={() => onOpenChange?.(false)}
          aria-label="Close"
        >
          <X className="size-4" />
        </button>
        {children}
      </aside>
    </div>
  );
}

interface SheetHeaderProps {
  children: ReactNode;
  className?: string;
}

export function SheetHeader({ children, className }: SheetHeaderProps) {
  return (
    <div className={cn("mb-5 space-y-1", className)}>
      {children}
    </div>
  );
}

interface SheetTitleProps {
  children: ReactNode;
  className?: string;
}

export function SheetTitle({ children, className }: SheetTitleProps) {
  return (
    <h2 className={cn("text-lg font-semibold", className)}>
      {children}
    </h2>
  );
}

interface SheetDescriptionProps {
  children: ReactNode;
  className?: string;
}

export function SheetDescription({
  children,
  className,
}: SheetDescriptionProps) {
  return (
    <p className={cn("text-sm text-muted-foreground", className)}>
      {children}
    </p>
  );
}