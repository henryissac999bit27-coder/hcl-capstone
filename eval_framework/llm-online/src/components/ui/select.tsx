
import * as React from "react";
import { cn } from "@/lib/utils";

type SelectContextType = {
  value: string;
  onValueChange: (value: string) => void;
};

const SelectContext = React.createContext<SelectContextType>({
  value: "",
  onValueChange: () => {},
});

type SelectProps = {
  value?: string;
  defaultValue?: string;
  onValueChange?: (value: string) => void;
  children: React.ReactNode;
};

function Select({
  value,
  defaultValue,
  onValueChange,
  children,
}: SelectProps) {
  const [internal, setInternal] = React.useState(defaultValue || "");

  const currentValue = value ?? internal;

  const trigger = React.Children.toArray(children).find(
    (child) =>
      React.isValidElement(child) && child.type === SelectTrigger
  ) as React.ReactElement<any> | undefined;

  const content = React.Children.toArray(children).find(
    (child) =>
      React.isValidElement(child) && child.type === SelectContent
  ) as React.ReactElement<any> | undefined;

  const placeholderElement = trigger
    ? React.Children.toArray(trigger.props.children).find(
        (child) =>
          React.isValidElement(child) && child.type === SelectValue
      ) as React.ReactElement<any> | undefined
    : undefined;

  const options = content
    ? React.Children.toArray(content.props.children)
        .filter(
          (child) =>
            React.isValidElement(child) && child.type === SelectItem
        ) as React.ReactElement<any>[]
    : [];

  const handleChange = (nextValue: string) => {
    if (value === undefined) {
      setInternal(nextValue);
    }
    onValueChange?.(nextValue);
  };

  return (
    <select
      aria-label={trigger?.props["aria-label"] || "Select option"}
      value={currentValue}
      onChange={(event) => handleChange(event.target.value)}
      className={cn(
        "flex h-10 w-full rounded-md border border-input bg-background px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-ring",
        trigger?.props.className
      )}
    >
      <option value="">
        {placeholderElement?.props.placeholder || "Select..."}
      </option>

      {options.map((option) => (
        <option key={option.props.value} value={option.props.value}>
          {option.props.children}
        </option>
      ))}
    </select>
  );
}

function SelectTrigger(_props: any) {
  return null;
}

function SelectValue(_props: { placeholder?: string }) {
  return null;
}

function SelectContent(_props: { children: React.ReactNode }) {
  return null;
}

function SelectItem(_props: {
  value: string;
  children: React.ReactNode;
}) {
  return null;
}

export {
  Select,
  SelectTrigger,
  SelectValue,
  SelectContent,
  SelectItem,
};
