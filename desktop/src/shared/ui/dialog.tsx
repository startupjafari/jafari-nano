import * as React from 'react';
import { Dialog as DialogPrimitive } from 'radix-ui';
import { X } from 'lucide-react';

import { cn } from '../lib/utils';

function Dialog(props: React.ComponentProps<typeof DialogPrimitive.Root>) {
  return <DialogPrimitive.Root data-slot="dialog" {...props} />;
}

function DialogTrigger(props: React.ComponentProps<typeof DialogPrimitive.Trigger>) {
  return <DialogPrimitive.Trigger data-slot="dialog-trigger" {...props} />;
}

function DialogClose(props: React.ComponentProps<typeof DialogPrimitive.Close>) {
  return <DialogPrimitive.Close data-slot="dialog-close" {...props} />;
}

/**
 * Desktop modal look, shared with AlertDialog. The backdrop is a plain dim with
 * no blur (Windows «Smoke» material). The window has an 8 px radius (Windows
 * geometry for dialogs), 20 px padding, a 1 px border and a moderate shadow
 * (`--shadow-dialog`, Fluent 2 elevation; not the web `shadow-lg`). It fades
 * in with a slight scale in 120 ms; under reduced motion the global rule in
 * styles/index.css drops the scale and keeps the fade. macOS anchors it near
 * the top of the window like a sheet; Windows and Linux centre it. `data-os` is
 * set on <html> by app/platform.ts.
 */
export const MODAL_OVERLAY =
  'fixed inset-0 bg-overlay/40 duration-(--motion-micro) data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=closed]:animate-out data-[state=closed]:fade-out-0';
export const MODAL_CONTENT =
  'fixed top-1/2 left-1/2 grid max-h-[calc(100vh-3rem)] w-full max-w-lg -translate-x-1/2 -translate-y-1/2 gap-4 overflow-y-auto rounded-(--radius-surface) border border-border bg-card p-5 shadow-(--shadow-dialog) outline-none [[data-os=macos]_&]:top-12 [[data-os=macos]_&]:max-h-[calc(100vh-6rem)] [[data-os=macos]_&]:translate-y-0 [[data-os=macos]_&]:origin-top ' +
  'duration-(--motion-micro) data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-97 data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=closed]:zoom-out-97';

function DialogOverlay({
  className,
  ...props
}: React.ComponentProps<typeof DialogPrimitive.Overlay>) {
  return (
    <DialogPrimitive.Overlay
      data-slot="dialog-overlay"
      className={cn(MODAL_OVERLAY, 'z-50', className)}
      {...props}
    />
  );
}

function DialogContent({
  className,
  children,
  showCloseButton = true,
  ...props
}: React.ComponentProps<typeof DialogPrimitive.Content> & { showCloseButton?: boolean }) {
  return (
    <DialogPrimitive.Portal data-slot="dialog-portal">
      <DialogOverlay />
      <DialogPrimitive.Content
        data-slot="dialog-content"
        className={cn(MODAL_CONTENT, 'z-50', className)}
        {...props}
      >
        {children}
        {showCloseButton && (
          <DialogPrimitive.Close
            data-slot="dialog-close"
            // Фокус — общее кольцо 2 px (styles/desktop.css), без своего `ring`: иначе кольца два.
            className="absolute top-5 right-4 inline-flex size-6 items-center justify-center rounded-sm text-muted-foreground opacity-70 transition-[opacity,background-color] hover:bg-muted hover:opacity-100 focus-visible:opacity-100 active:bg-foreground/15 disabled:pointer-events-none"
          >
            <X className="size-4" aria-hidden />
            <span className="sr-only">Закрыть</span>
          </DialogPrimitive.Close>
        )}
      </DialogPrimitive.Content>
    </DialogPrimitive.Portal>
  );
}

function DialogHeader({ className, ...props }: React.ComponentProps<'div'>) {
  return (
    <div data-slot="dialog-header" className={cn('flex flex-col gap-2', className)} {...props} />
  );
}

function DialogFooter({ className, ...props }: React.ComponentProps<'div'>) {
  return (
    <div
      data-slot="dialog-footer"
      className={cn('flex items-center justify-end gap-2', className)}
      {...props}
    />
  );
}

function DialogTitle({ className, ...props }: React.ComponentProps<typeof DialogPrimitive.Title>) {
  return (
    <DialogPrimitive.Title
      data-slot="dialog-title"
      className={cn('text-title', className)}
      {...props}
    />
  );
}

function DialogDescription({
  className,
  ...props
}: React.ComponentProps<typeof DialogPrimitive.Description>) {
  return (
    <DialogPrimitive.Description
      data-slot="dialog-description"
      className={cn('text-body text-muted-foreground', className)}
      {...props}
    />
  );
}

export {
  Dialog,
  DialogTrigger,
  DialogClose,
  DialogOverlay,
  DialogContent,
  DialogHeader,
  DialogFooter,
  DialogTitle,
  DialogDescription,
};
